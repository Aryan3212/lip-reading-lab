"""Local Apple Silicon MLX LLM viseme-aware polisher & 10-clip benchmark."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from espnet.asr.asr_utils import add_results_to_json
from eval_baseline import load_eval_sentences, word_error_rate
from silent_type import _format_sentence, load_personalized_pipeline

DEFAULT_LLM = "mlx-community/Qwen2.5-3B-Instruct-4bit"

SYSTEM_PROMPT = (
    "You are a silent lip-reading post-processor. "
    "Lip-reading models often confuse words that look identical on the lips "
    "(homophenes like p/b/m, f/v, t/d/n/l/s/z, sh/ch/j, k/g, or dropped endings). "
    "Given raw lip-reading candidate(s), reconstruct the single most natural English sentence "
    "that matches the same lip movements and word count. "
    "Do NOT add extra sentences, explanations, or quotes. Output ONLY the cleaned sentence."
)


class MlxLipPolisher:
    """Fast local M1 GPU LLM polisher via mlx-lm."""

    def __init__(self, model_id: str = DEFAULT_LLM) -> None:
        from mlx_lm import load

        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)

    def polish(self, candidates: list[str], max_tokens: int = 64) -> tuple[str, float]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        cleaned = [c.strip() for c in candidates if c and c.strip()]
        if not cleaned:
            return "", 0.0

        if len(cleaned) == 1:
            user_msg = f"Raw lip-reading output:\n{cleaned[0]}\n\nCorrected sentence:"
        else:
            numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(cleaned))
            user_msg = f"Top lip-reading beam hypotheses:\n{numbered}\n\nBest corrected sentence:"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        t0 = time.perf_counter()
        out = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        result = " ".join(out.strip().splitlines()[0].strip().strip('"').split())
        return result, dt_ms


def run_benchmark(adapter_path: Path, llm_id: str, count: int = 10) -> None:
    sents = load_eval_sentences(Path("eval_script.txt"))[:count]
    clips = [Path(f"eval_clips/eval_{i:02d}.mp4") for i in range(1, count + 1)]

    print(f"Loading Auto-AVSR + LoRA ({adapter_path.name}, ctc=0.3, lm=0.2, beam=12)...")
    pipe = load_personalized_pipeline(
        adapter_path=adapter_path,
        rank=8,
        ctc_weight=0.3,
        lm_weight=0.2,
        beam_size=12,
        config_path=Path("configs/LRS3_V_WER19.1.ini"),
    )
    e2e = pipe.model.model
    token_list = pipe.model.token_list
    beam_search = pipe.model.beam_search
    mps = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    e2e.encoder.to(mps).eval()
    e2e.ctc.to("cpu").eval()
    e2e.decoder.to("cpu").eval()
    beam_search.to("cpu").eval()

    # Step 1: Extract CTC greedy + Beam top-5 for all clips (freeing Auto-AVSR before LLM if desired,
    # or keeping both in 8 GB M1 — 250M FP32 ~1GB + 3B 4-bit ~1.8GB = ~2.8GB total!)
    rows = []
    cache_dir = Path("eval_clips/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    for idx, (ref, clip) in enumerate(zip(sents, clips), start=1):
        cfile = cache_dir / f"{clip.stem}.pt"
        if cfile.exists():
            vid = torch.load(cfile, map_location="cpu", weights_only=True)
        else:
            lm = pipe.process_landmarks(str(clip), None)
            vid = pipe.dataloader.load_data(str(clip), lm)
            torch.save(vid.cpu(), cfile)

        t0 = time.perf_counter()
        with torch.no_grad():
            enc_out, _ = e2e.encoder(vid.unsqueeze(0).to(mps), None)
            enc_cpu = enc_out.squeeze(0).cpu()
            if mps.type == "mps":
                torch.mps.synchronize()
            logits = e2e.ctc.ctc_lo(enc_cpu)
            ids = torch.argmax(logits, dim=-1).tolist()
        ctc_ms = (time.perf_counter() - t0) * 1000.0
        toks, prev = [], -1
        for i in ids:
            if i != prev and i != 0:
                toks.append(token_list[i])
            prev = i
        ctc_txt = _format_sentence("".join(toks).replace("▁", " ").strip())

        with torch.no_grad():
            nbest = beam_search(enc_cpu)
        beam_hyps = []
        for h in nbest[:5]:
            raw = add_results_to_json([h.asdict()], token_list).replace("▁", " ").replace("<eos>", "").strip()
            fmt = _format_sentence(raw)
            if fmt and fmt not in beam_hyps:
                beam_hyps.append(fmt)
        beam_top1 = beam_hyps[0] if beam_hyps else ctc_txt
        rows.append({"idx": idx, "ref": ref, "ctc": ctc_txt, "ctc_ms": ctc_ms, "beam1": beam_top1, "beam5": beam_hyps})

    # Free PyTorch MPS cache before loading MLX LLM for peak M1 8 GB headroom
    del pipe, e2e, beam_search
    if mps.type == "mps":
        torch.mps.empty_cache()

    print(f"\nLoading local MLX LLM: {llm_id} ...")
    polisher = MlxLipPolisher(llm_id)

    modes = ["ctc", "ctc+llm", "beam1", "beam5+llm"]
    totals_all = {m: [0, 0] for m in modes}
    totals_9 = {m: [0, 0] for m in modes}  # excluding clipped 1.9s #09
    llm_times = []

    print("\n================ 10-SENTENCE MLX LLM POLISH BENCHMARK ================")
    for r in rows:
        ctc_llm, ms1 = polisher.polish([r["ctc"]])
        beam5_llm, ms2 = polisher.polish(r["beam5"])
        llm_times.extend([ms1, ms2])

        preds = {
            "ctc": r["ctc"],
            "ctc+llm": ctc_llm,
            "beam1": r["beam1"],
            "beam5+llm": beam5_llm,
        }
        print(f"\n[#{r['idx']:02d}] REF: {r['ref']}")
        for m in modes:
            e, n = word_error_rate(r["ref"], preds[m])
            totals_all[m][0] += e
            totals_all[m][1] += n
            if r["idx"] != 9:
                totals_9[m][0] += e
                totals_9[m][1] += n
            print(f"  {m:10s} ({100*e/n:5.1f}%): {preds[m]}")

    print("\n========================= SUMMARY WER =========================")
    print(f"Average MLX LLM polish latency: {sum(llm_times)/len(llm_times):.0f} ms on M1 GPU")
    for m in modes:
        e10, n10 = totals_all[m]
        e9, n9 = totals_9[m]
        print(
            f"  {m:10s} | All 10: {100*e10/n10:5.1f}% ({e10:2d}/{n10}) "
            f"| 9 complete: {100*e9/n9:5.1f}% ({e9:2d}/{n9})"
        )
    print("===============================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", type=Path, default=Path("lora_sweep_r8.pt"))
    parser.add_argument("--llm", type=str, default=DEFAULT_LLM)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    run_benchmark(args.lora, args.llm, args.count)
