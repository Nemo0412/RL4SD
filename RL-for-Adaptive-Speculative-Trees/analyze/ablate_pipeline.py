"""System & pipeline ablation on identical draft trees (T=0).

Compares 5 execution modes of the exact same trained joint policy (verifying identical
outputs and width/size actions across all 5 modes) alongside fixed EAGLE-3 (d=8, k=10, T=60):
  E  Eager PyTorch, sequential  (no CUDA graph, no pipeline; syncs before every draft layer)
  S  Fused CUDA graph, sequential (CUDA graph + fused obs, NO one-layer-ahead pipeline)
  U  Unfused CUDA graph + pipeline (_fill_width_obs + graphed MLP, overlapped one layer ahead)
  P  Fused CUDA graph + pipeline   (full Ours: launch_scores + one-layer-ahead overlap)
  R  Zero-overhead replay          (replays recorded width & size actions; pure policy ceiling)

Decomposition (on the exact same prompts and GPU run):
  - Pure policy gain          : R vs EAGLE3
  - Total system/pipeline gain: P vs E
    - CUDA Graph + fused obs  : S vs E
    - One-layer-ahead pipeline: P vs S
    - Fused obs-in-graph      : P vs U
    - Remaining overhead      : (T_P - T_R) / T_P

Usage:
  PYTHONPATH=. python analyze/ablate_pipeline.py \\
    --family qwen3 --base-model-path Qwen/Qwen3-14B --ea-model-path AngelSlim/Qwen3-14B_eagle3 \\
    --joint-model checkpoints/f1_q14b_joint/ppo_speculative_decoder_controller_step_260000.zip \\
    --out results/ablation/q14b_pipeline.json
"""
import argparse, json, os, re, time
import torch
from eagle.model.ea_model import EaModel

SYS_PROMPT = (
    "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, "
    "while being safe.  Your answers should not include any harmful, unethical, racist, sexist, "
    "toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased "
    "and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, "
    "explain why instead of answering something not correct. If you don't know the answer to a "
    "question, please don't share false information."
)


def format_prompt(tok, family: str, text: str, no_system: bool) -> str:
    if family == "vicuna":
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()
    msgs = [] if no_system else [{"role": "system", "content": SYS_PROMPT}]
    msgs.append({"role": "user", "content": text})
    kw = dict(tokenize=False, add_generation_prompt=True)
    if family == "qwen3":
        kw["enable_thinking"] = False
    prompt = tok.apply_chat_template(msgs, **kw)
    if family == "gptoss":
        prompt = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", prompt)
        if "# Valid channels:" in prompt:
            prompt += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
    return prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, choices=["qwen3", "llama3chat", "vicuna", "gptoss"])
    p.add_argument("--base-model-path", required=True)
    p.add_argument("--ea-model-path", required=True)
    p.add_argument("--joint-model", required=True)
    p.add_argument("--benches", nargs="+", default=["mt_bench", "gsm8k", "humaneval"])
    p.add_argument("--num-questions", type=int, default=40, help="Questions per benchmark (turn 0, T=0).")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--no-system", action="store_true")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--size-map", type=int, nargs="+", default=None)
    p.add_argument("--width-map", type=int, nargs="+", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    dtype = torch.bfloat16 if args.family == "gptoss" else torch.float16
    model = EaModel.from_pretrained(
        base_model_path=args.base_model_path,
        ea_model_path=args.ea_model_path,
        total_token=200, depth=args.depth, top_k=10,
        torch_dtype=dtype, low_cpu_mem_usage=True, device_map="auto",
        use_dyn_joint=True, joint_model=args.joint_model,
        width_map=args.width_map, size_map=args.size_map,
    ).eval()
    tok = model.get_tokenizer()
    is_llama3 = (args.family == "llama3chat")
    real_w, real_s = model.dyn_width_ffn, model.dyn_size_ffn
    obs_dim = real_w.obs_dim
    rich = (obs_dim == 109)
    N = 50 if rich else (obs_dim - 3) // 2

    # --- Wrapper classes for the 5 exact-same-tree execution modes ---
    class EagerSyncWidth(torch.nn.Module):
        """E: Eager PyTorch obs + MLP + immediate sync (no CUDA graph, no pipeline)."""
        def __init__(self, log):
            super().__init__()
            self.log = log
            self._k = 10
        def launch(self, obs): pass
        def launch_scores(self, scores, local, scalars):
            dev = scores.device
            s = scores.reshape(-1).float()
            l = local.reshape(-1).float()
            m = min(N, s.numel())
            obs = torch.zeros(1, obs_dim, dtype=torch.float32, device=dev)
            top_s = torch.topk(s, m).values
            top_l = torch.topk(l, m).values
            obs[0, :m] = top_s
            obs[0, N:N + m] = top_l
            obs[0, 2 * N] = float(scalars[0])
            obs[0, 2 * N + 1] = float(scalars[1])
            obs[0, 2 * N + 2] = float(scalars[2])
            if rich:
                k10 = min(10, m)
                p_s = top_s.exp()
                obs[0, 2 * N + 3] = p_s[0]
                obs[0, 2 * N + 4] = p_s[:k10].sum()
                obs[0, 2 * N + 5] = p_s.sum()
                obs[0, 2 * N + 6] = torch.logsumexp(top_s[:k10], 0)
                obs[0, 2 * N + 7] = top_s[0] - top_s[k10 - 1]
                obs[0, 2 * N + 8] = top_l[:k10].exp().mean()
            idx = int(real_w._run(obs).item())
            self._k = real_w.action_map[idx]
        def result(self):
            self.log.append(self._k)
            return self._k

    class EagerSize(torch.nn.Module):
        def __init__(self, log):
            super().__init__()
            self.log = log
        def forward(self, obs):
            s = real_s.action_map[int(real_s._run(obs).item())]
            self.log.append(s)
            return s

    class SyncFusedWidth(torch.nn.Module):
        """S: Fused CUDA graph, but immediately synchronises before layer i EA forward (no pipeline)."""
        def __init__(self, log):
            super().__init__()
            self.log = log
            self._k = 10
        def launch(self, obs): pass
        def launch_scores(self, scores, local, scalars):
            real_w.launch_scores(scores, local, scalars)
            self._k = real_w.result()
        def result(self):
            self.log.append(self._k)
            return self._k

    class UnfusedPipeWidth(torch.nn.Module):
        """U: Unfused _fill_width_obs + CUDA-graphed MLP + one-layer-ahead pipeline."""
        def __init__(self, log):
            super().__init__()
            self.log = log
        def launch(self, obs):
            real_w.launch(obs)
        def result(self):
            k = real_w.result()
            self.log.append(k)
            return k

    class FusedPipeWidth(torch.nn.Module):
        """P0 (single-stream) or P (multi-stream real CUDA pipeline): fused launch_scores + 1-ahead overlap."""
        def __init__(self, log, side_stream: bool):
            super().__init__()
            self.log = log
            self.side_stream = side_stream
        def launch(self, obs): pass
        def launch_scores(self, scores, local, scalars):
            real_w.use_side_stream = self.side_stream
            real_w.launch_scores(scores, local, scalars)
        def result(self):
            k = real_w.result()
            self.log.append(k)
            return k

    class ReplayWidth(torch.nn.Module):
        """R: Zero-overhead replay of recorded width actions (no obs, no MLP, no sync)."""
        def __init__(self, actions):
            super().__init__()
            self._it = iter(actions)
        def launch(self, obs): pass
        def launch_scores(self, scores, local, scalars): pass
        def result(self):
            return next(self._it)

    class GraphedSize(torch.nn.Module):
        def __init__(self, log=None, replay=None):
            super().__init__()
            self.log = log
            self._it = iter(replay) if replay is not None else None
        def forward(self, obs):
            if self._it is not None:
                return next(self._it)
            s = int(real_s(obs))
            if self.log is not None:
                self.log.append(s)
            return s
        def run_top200(self, top_vals, n, cnet_step, initial_len_posi):
            if self._it is not None:
                return next(self._it)
            s = int(real_s.run_top200(top_vals, n, cnet_step, initial_len_posi))
            if self.log is not None:
                self.log.append(s)
            return s

    def run_mode(ids, mode, ref_logs=None):
        wl, sl = [], []
        if mode == "EAGLE3":
            model.dyn_width_ffn = None
            model.dyn_size_ffn = None
            model.ea_layer.depth = 8
            model.ea_layer.top_k = 10
            model.ea_layer.total_tokens = 60
        else:
            model.ea_layer.depth = args.depth
            model.ea_layer.top_k = 10
            model.ea_layer.total_tokens = 200
            if mode == "REF":
                model.dyn_width_ffn = FusedPipeWidth(wl, side_stream=True)
                model.dyn_size_ffn = GraphedSize(log=sl)
            elif mode == "E":
                model.dyn_width_ffn = EagerSyncWidth(wl)
                model.dyn_size_ffn = EagerSize(sl)
            elif mode == "S":
                real_w.use_side_stream = False
                model.dyn_width_ffn = SyncFusedWidth(wl)
                model.dyn_size_ffn = GraphedSize(log=sl)
            elif mode == "U":
                real_w.use_side_stream = True
                model.dyn_width_ffn = UnfusedPipeWidth(wl)
                model.dyn_size_ffn = GraphedSize(log=sl)
            elif mode == "P0":
                model.dyn_width_ffn = FusedPipeWidth(wl, side_stream=False)
                model.dyn_size_ffn = GraphedSize(log=sl)
            elif mode == "P":
                model.dyn_width_ffn = FusedPipeWidth(wl, side_stream=True)
                model.dyn_size_ffn = GraphedSize(log=sl)
            elif mode == "R":
                model.dyn_width_ffn = ReplayWidth(ref_logs[0])
                model.dyn_size_ffn = GraphedSize(replay=ref_logs[1])
            else:
                raise ValueError(mode)

        torch.cuda.synchronize()
        t0 = time.time()
        out, new_tok, idx, _, _ = model.eagenerate(
            ids, temperature=0.0, max_new_tokens=512, log=True, is_llama3=is_llama3, pre_len=True
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        return out, dt, int(new_tok), int(idx) + 1, wl, sl

    MODES = ["E", "S", "P0", "P", "R"] if rich else ["E", "S", "U", "P0", "P", "R"]
    summary = {"args": vars(args), "benches": {}, "overall": {}}
    tot_T = {m: 0.0 for m in MODES + ["EAGLE3"]}
    tot_tok = {m: 0 for m in MODES + ["EAGLE3"]}
    tot_cyc = {m: 0 for m in MODES + ["EAGLE3"]}
    tot_dec = 0
    tot_kept = tot_dropped = 0

    with torch.no_grad():
        for b_idx, bench in enumerate(args.benches):
            qfile = f"eagle/data/{bench}/question.jsonl"
            qs = [json.loads(l) for l in open(qfile)][:args.num_questions]
            bT = {m: 0.0 for m in MODES + ["EAGLE3"]}
            bTok = {m: 0 for m in MODES + ["EAGLE3"]}
            bCyc = {m: 0 for m in MODES + ["EAGLE3"]}
            bDec = bKept = bDrop = 0

            # Warmup on first prompt across all modes
            w_ids = torch.as_tensor(tok([format_prompt(tok, args.family, qs[0]["turns"][0], args.no_system)],
                                        add_special_tokens=False).input_ids).cuda()
            _, _, _, _, w_wl, w_sl = run_mode(w_ids, "REF")
            for m in ["EAGLE3"] + MODES:
                run_mode(w_ids, m, (w_wl, w_sl))

            for i, q in enumerate(qs):
                prompt = format_prompt(tok, args.family, q["turns"][0], args.no_system)
                ids = torch.as_tensor(tok([prompt], add_special_tokens=False).input_ids)[:, :1920].cuda()
                ref_out, _, _, _, ref_wl, ref_sl = run_mode(ids, "REF")
                e3_out, e3_dt, e3_tok, e3_cyc, _, _ = run_mode(ids, "EAGLE3")

                for r in range(args.repeats):
                    shift = (i + r) % len(MODES)
                    order = MODES[shift:] + MODES[:shift]
                    res = {}
                    for m in order:
                        res[m] = run_mode(ids, m, (ref_wl, ref_sl))
                    ok = (
                        all(torch.equal(res[m][0], ref_out) for m in MODES)
                        and all(res[m][4] == ref_wl and res[m][5] == ref_sl for m in MODES if m != "R")
                    )
                    if not ok:
                        bDrop += 1
                        continue
                    bKept += 1
                    bT["EAGLE3"] += e3_dt; bTok["EAGLE3"] += e3_tok; bCyc["EAGLE3"] += e3_cyc
                    for m in MODES:
                        bT[m] += res[m][1]; bTok[m] += res[m][2]; bCyc[m] += res[m][3]
                    bDec += len(ref_wl)

                if (i + 1) % 10 == 0 or (i + 1) == len(qs):
                    print(f"[{bench} {i+1}/{len(qs)}] kept={bKept} drop={bDrop} | "
                          + " ".join(f"{m}:{bTok[m]/max(bT[m],1e-9):.1f}" for m in ["EAGLE3"] + MODES), flush=True)

            b_res = {
                "kept": bKept, "dropped": bDrop, "width_decisions": bDec,
                "modes": {
                    m: dict(
                        tok_s=bTok[m] / max(bT[m], 1e-9),
                        al=bTok[m] / max(bCyc[m], 1),
                        wall_s=bT[m], tokens=bTok[m], cycles=bCyc[m],
                    )
                    for m in ["EAGLE3"] + MODES
                },
            }
            summary["benches"][bench] = b_res
            for m in ["EAGLE3"] + MODES:
                tot_T[m] += bT[m]; tot_tok[m] += bTok[m]; tot_cyc[m] += bCyc[m]
            tot_dec += bDec; tot_kept += bKept; tot_dropped += bDrop

    ov = {
        m: dict(
            tok_s=tot_tok[m] / max(tot_T[m], 1e-9),
            al=tot_tok[m] / max(tot_cyc[m], 1),
            wall_s=tot_T[m], tokens=tot_tok[m], cycles=tot_cyc[m],
        )
        for m in ["EAGLE3"] + MODES
    }
    e3_tps = ov["EAGLE3"]["tok_s"]
    summary["overall"] = {
        "kept": tot_kept, "dropped": tot_dropped, "width_decisions": tot_dec,
        "modes": ov,
        "decomposition": {
            "pure_policy_vs_eagle3_pct": 100.0 * (ov["R"]["tok_s"] / e3_tps - 1.0),
            "full_ours_vs_eagle3_pct": 100.0 * (ov["P"]["tok_s"] / e3_tps - 1.0),
            "eager_ours_vs_eagle3_pct": 100.0 * (ov["E"]["tok_s"] / e3_tps - 1.0),
            "total_system_P_vs_E_pct": 100.0 * (ov["P"]["tok_s"] / ov["E"]["tok_s"] - 1.0),
            "cuda_graph_S_vs_E_pct": 100.0 * (ov["S"]["tok_s"] / ov["E"]["tok_s"] - 1.0),
            "single_stream_pipe_P0_vs_S_pct": 100.0 * (ov["P0"]["tok_s"] / ov["S"]["tok_s"] - 1.0),
            "multi_stream_P_vs_P0_pct": 100.0 * (ov["P"]["tok_s"] / ov["P0"]["tok_s"] - 1.0),
            "pipeline_P_vs_S_pct": 100.0 * (ov["P"]["tok_s"] / ov["S"]["tok_s"] - 1.0),
            "fused_obs_P_vs_U_pct": (100.0 * (ov["P"]["tok_s"] / ov["U"]["tok_s"] - 1.0)) if "U" in ov else None,
            "remaining_overhead_P_vs_R_pct": 100.0 * (tot_T["P"] - tot_T["R"]) / max(tot_T["P"], 1e-9),
            "eager_overhead_E_vs_R_pct": 100.0 * (tot_T["E"] - tot_T["R"]) / max(tot_T["E"], 1e-9),
            "us_per_cycle_E": 1e6 * (tot_T["E"] - tot_T["R"]) / max(tot_cyc["R"], 1),
            "us_per_cycle_S": 1e6 * (tot_T["S"] - tot_T["R"]) / max(tot_cyc["R"], 1),
            "us_per_cycle_U": (1e6 * (tot_T["U"] - tot_T["R"]) / max(tot_cyc["R"], 1)) if "U" in ov else None,
            "us_per_cycle_P0": 1e6 * (tot_T["P0"] - tot_T["R"]) / max(tot_cyc["R"], 1),
            "us_per_cycle_P": 1e6 * (tot_T["P"] - tot_T["R"]) / max(tot_cyc["R"], 1),
        },
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PIPELINE & SYSTEM ABLATION ================")
    print(f"kept={tot_kept} dropped={tot_dropped} cycles={tot_cyc['R']} width_dec={tot_dec} ({tot_dec/max(tot_cyc['R'],1):.2f}/cyc)")
    labels = {
        "EAGLE3": "EAGLE-3 (d=8, k=10, T=60)",
        "E":      "Ours - Eager seq (no graph, no pipe)",
        "S":      "Ours - Fused graph seq (no pipe)",
        "U":      "Ours - Unfused graph + multi-stream",
        "P0":     "Ours - Fused graph + 1-stream pipe",
        "P":      "Ours - Fused graph + multi-stream (Full)",
        "R":      "Ours - Zero-overhead replay (Oracle)",
    }
    for m in ["EAGLE3"] + MODES:
        tps = ov[m]["tok_s"]
        al = ov[m]["al"]
        rel = 100.0 * (tps / e3_tps - 1.0)
        print(f"  {m:6s} | {labels[m]:40s} | {tps:7.2f} tok/s ({rel:+5.2f}% vs E3) | AL={al:.2f}")
    d = summary["overall"]["decomposition"]
    print("------------------------------------------------------------")
    print(f"  Pure policy gain (R vs E3)        : {d['pure_policy_vs_eagle3_pct']:+.2f}%")
    print(f"  Naive eager policy (E vs E3)      : {d['eager_ours_vs_eagle3_pct']:+.2f}%  (overhead {d['eager_overhead_E_vs_R_pct']:.2f}%, {d['us_per_cycle_E']:.0f} us/cyc)")
    print(f"  + CUDA graph + fused (S vs E)     : {d['cuda_graph_S_vs_E_pct']:+.2f}%  (overhead {100*(tot_T['S']-tot_T['R'])/max(tot_T['S'],1e-9):.2f}%, {d['us_per_cycle_S']:.0f} us/cyc)")
    print(f"  + 1-stream 1-ahead (P0 vs S)      : {d['single_stream_pipe_P0_vs_S_pct']:+.2f}%  (overhead {100*(tot_T['P0']-tot_T['R'])/max(tot_T['P0'],1e-9):.2f}%, {d['us_per_cycle_P0']:.0f} us/cyc)")
    print(f"  + Multi-stream CUDA (P vs P0)     : {d['multi_stream_P_vs_P0_pct']:+.2f}%  (overhead {d['remaining_overhead_P_vs_R_pct']:.2f}%, {d['us_per_cycle_P']:.0f} us/cyc)")
    print(f"  + Total pipeline (P vs S)         : {d['pipeline_P_vs_S_pct']:+.2f}%")
    if "U" in ov:
        print(f"  + Fused obs-in-graph (P vs U)     : {d['fused_obs_P_vs_U_pct']:+.2f}%  (U overhead {100*(tot_T['U']-tot_T['R'])/max(tot_T['U'],1e-9):.2f}%, {d['us_per_cycle_U']:.0f} us/cyc)")
    print(f"  Total system speedup (P vs E)   : {d['total_system_P_vs_E_pct']:+.2f}%")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
