"""Generate answers with local models.

Usage:
python3 gen_model_answer.py --model-path lmsys/fastchat-t5-3b-v1.0 --model-id fastchat-t5-3b-v1.0
"""
import argparse
import json
import os
script_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(script_dir)
from accelerate.utils import set_seed
set_seed(0)
import time

import shortuuid
from fastchat.llm_judge.common import load_questions
from tqdm import tqdm

try:
    from ..model.ea_model import EaModel
    from ..model.kv_cache import initialize_past_key_values
    from ..model.utils import *
except:
    from eagle.model.ea_model import EaModel
    from eagle.model.kv_cache import initialize_past_key_values
    from eagle.model.utils import *



def run_eval(
        base_model_path,
        ea_model_path,
        model_id,
        question_file,
        question_begin,
        question_end,
        answer_file,
        max_new_token,
        num_choices,
        num_gpus_per_model,
        num_gpus_total,
        max_gpu_memory,
        temperature,
        args
):
    questions = load_questions(question_file, question_begin, question_end)
    if getattr(args, "skip_mixed_ids", None):
        questions = [q for q in questions if q["question_id"] not in args.skip_mixed_ids]
    # random shuffle the questions to balance the loading
    # random.shuffle(questions)
    # with open(f"data/{args.bench_name}/model_ids/{args.model_id}.shuffled_ids", "w") as fout:
    #     json.dump(shuffled_ids, fout)

    # Split the question file into `num_gpus` files
    assert num_gpus_total % num_gpus_per_model == 0
    use_ray = num_gpus_total // num_gpus_per_model > 1

    if use_ray:
        get_answers_func = ray.remote(num_gpus=num_gpus_per_model)(
            get_model_answers
        ).remote
    else:
        get_answers_func = get_model_answers

    chunk_size = len(questions) // (num_gpus_total // num_gpus_per_model)  # // 2
    ans_handles = []
    for i in range(0, len(questions), chunk_size):
        ans_handles.append(
            get_answers_func(
                base_model_path,
                ea_model_path,
                model_id,
                questions[i: i + chunk_size],
                answer_file,
                max_new_token,
                num_choices,
                num_gpus_per_model,
                max_gpu_memory,
                temperature,
                args
            )
        )

    if use_ray:
        ray.get(ans_handles)


@torch.inference_mode()
def get_model_answers(
        base_model_path,
        ea_model_path,
        model_id,
        questions,
        answer_file,
        max_new_token,
        num_choices,
        num_gpus_per_model,
        max_gpu_memory,
        temperature,
        args
):
    # temperature = 0.0

    model = EaModel.from_pretrained(
        base_model_path=base_model_path,
        ea_model_path=ea_model_path,
        total_token=args.total_token,
        depth=args.depth,
        top_k=args.top_k,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_dyn_len=args.use_dyn_depth,
        use_dyn_token=args.use_dyn_token,
        use_rl=args.use_rl,
        token_model=args.token_model,
        depth_model=args.depth_model,
        dyn_depth_type=args.dyn_depth_type,
        use_dyn_width=args.use_dyn_width,
        width_model=args.width_model,
        use_dyn_joint=args.use_dyn_joint,
        joint_model=args.joint_model,
        width_map=args.width_map,
        size_map=args.size_map,
        device_map="auto"
    )

    tokenizer = model.get_tokenizer()

    if temperature > 1e-5:
        logits_processor = prepare_logits_processor(temperature=temperature)
    else:
        logits_processor = None

    model.eval()
    if args.ddd:  # DDD baseline, arXiv 2409.00142: S={5,7,9}, x=-0.3 (run with --depth 10 --top-k 10 --total-token 60)
        model.ea_layer.ddd_steps, model.ea_layer.ddd_x = {5, 7, 9}, -0.3
    model.ea_layer.no_pipeline = args.no_pipeline  # sequential width policy (trained with rl_joint --no_pipeline)
    if args.fast_sys:
        model.fast_sys = True
        model.ea_layer.fast_tree_finalization = True
        if not args.no_draft_graph and hasattr(model.ea_layer, "enable_draft_graph"):
            model.ea_layer.enable_draft_graph(args.width_map or [args.top_k])
    if args.no_draft_graph:
        model.ea_layer.use_draft_graph = False
    if args.eager:
        from eagle.model.ea_model import enable_eager_policy
        enable_eager_policy(model)
    if args.ablate:  # joint policy with agents switched off (default tree in their place); run with --total-token 60
        if args.ablate == "V": model.dyn_width_ffn = None  # size agent only: width top_k every layer to --depth
        if args.ablate in ("W", "D"): model.dyn_size_ffn = None  # width agent only: verify --total-token
        if args.ablate in ("D", "VD"):  # width agent restricted to stop (0) or 10
            _r = model.dyn_width_ffn.result; model.dyn_width_ffn.result = lambda: min(_r(), 10)
    if args.log_actions or args.replay_actions:  # record the joint policy's decisions, or replay recorded ones (same trees at T=0, no policy cost)
        _rec = json.load(open(args.replay_actions)) if args.replay_actions else {"width": [], "size": []}
        _w, _s, _wi, _si = model.dyn_width_ffn, model.dyn_size_ffn, iter(_rec["width"]), iter(_rec["size"])
        class _Width(torch.nn.Module):
            def launch(self, obs):
                if not args.replay_actions: _w.launch(obs)
            def launch_scores(self, scores, local, scalars):
                if not args.replay_actions: _w.launch_scores(scores, local, scalars)
            def result(self):
                if args.replay_actions: return next(_wi)
                k = _w.result(); _rec["width"].append(k); return k
        class _Size(torch.nn.Module):
            def forward(self, obs):
                if args.replay_actions: return next(_si)
                t = int(_s(obs)); _rec["size"].append(t); return t
            def run_top200(self, top_vals, n, cnet_step, initial_len_posi):
                if args.replay_actions: return next(_si)
                t = int(_s.run_top200(top_vals, n, cnet_step, initial_len_posi))
                _rec["size"].append(t); return t
        if not args.replay_actions and not hasattr(_s, "run_top200"):
            delattr(_Size, "run_top200")
        model.dyn_width_ffn, model.dyn_size_ffn = _Width(), _Size()
    print('Check model training state:', model.training)

    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    print('CUDA VISIBLE DEVICES:', cuda_visible_devices)

    question = questions[0]

    # warmup
    for _ in range(3):
        torch.manual_seed(0)

        messages = [
            {"role": "system", "content": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."},  # same as llama3 eval / rl_joint training
           ]
        turns = []
        idxs = []
        new_tokens = []
        wall_time = []
        for j in range(len(question["turns"])):
            qs = question["turns"][j]
            messages.append({
                "role": "user",
                "content": qs
            })
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            input_ids = tokenizer([prompt],add_special_tokens=False,).input_ids
            input_ids=[input_ids[0][:1920]]
            # try:
            torch.cuda.synchronize()
            start_time = time.time()

            output_ids, new_token, idx = model.eagenerate(
                torch.as_tensor(input_ids).cuda(),
                temperature=temperature,
                log=True,
            )
            torch.cuda.synchronize()
            total_time = time.time() - start_time
            output_ids = output_ids[0][len(input_ids[0]):]
            # be consistent with the template's stop_token_ids
            stop_token_ids = [
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|endoftext|>")
            ]

            if stop_token_ids:
                stop_token_ids_index = [
                    i
                    for i, id in enumerate(output_ids)
                    if id in stop_token_ids
                ]
                if len(stop_token_ids_index) > 0:
                    output_ids = output_ids[: stop_token_ids_index[0]]

            output = tokenizer.decode(
                output_ids,
                spaces_between_special_tokens=False,
            )
            # stop_str = "</s>"
            # if stop_str and output.find(stop_str) > 0:
            #     output = output[: output.find(stop_str)]
            for special_token in tokenizer.special_tokens_map.values():
                if isinstance(special_token, list):
                    for special_tok in special_token:
                        output = output.replace(special_tok, "")
                else:
                    output = output.replace(special_token, "")
            output = output.strip()



            turns.append(output)
            idxs.append(int(idx))
            new_tokens.append(int(new_token))
            wall_time.append(total_time)
            messages.append({
                "role": "assistant",
                "content": output
            })
    print('Warmup done')

    # questions=questions[6:]
    for question in tqdm(questions):

        choices = []
        for i in range(num_choices):
            torch.manual_seed(args.seed + i)
            messages = [
                {"role": "system", "content": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."},  # same as llama3 eval / rl_joint training
                ]
            turns = []
            idxs = []
            new_tokens = []
            wall_time = []
            dyn_depths=[]
            dyn_tokens=[]
            dtimes=[]
            dyn_layer_ks=[]
            for j in range(len(question["turns"])):
                qs = question["turns"][j]
                messages.append({
                    "role": "user",
                    "content": qs
                })
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )
                input_ids = tokenizer([prompt], add_special_tokens=False, ).input_ids
                #cut input_ids to max 1920 
                if len(input_ids[0]) > 1790:
                    input_ids = [input_ids[0][:1790]]
                # try:
                torch.cuda.synchronize()
                start_time = time.time()

                output_ids, new_token, idx,pre_len_time,pre_num = model.eagenerate(
                    torch.as_tensor(input_ids).cuda(),
                    temperature=temperature,
                    log=True,
                    pre_len=True,
                )
                torch.cuda.synchronize()
                total_time = time.time() - start_time
                output_ids = output_ids[0][len(input_ids[0]):]
                # be consistent with the template's stop_token_ids
                stop_token_ids = [
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|endoftext|>")
                ]

                if stop_token_ids:
                    stop_token_ids_index = [
                        i
                        for i, id in enumerate(output_ids)
                        if id in stop_token_ids
                    ]
                    if len(stop_token_ids_index) > 0:
                        output_ids = output_ids[: stop_token_ids_index[0]]

                output = tokenizer.decode(
                    output_ids,
                    spaces_between_special_tokens=False,
                )
                # stop_str = "</s>"
                # if stop_str and output.find(stop_str) > 0:
                #     output = output[: output.find(stop_str)]
                for special_token in tokenizer.special_tokens_map.values():
                    if isinstance(special_token, list):
                        for special_tok in special_token:
                            output = output.replace(special_tok, "")
                    else:
                        output = output.replace(special_token, "")
                output = output.strip()

                turns.append(output)
                idxs.append(int(idx))
                new_tokens.append(int(new_token))
                wall_time.append(total_time)
                dyn_tokens.extend(model.dyn_tokens)
                dyn_depths.extend(model.cnet_steps)
                dtimes.extend(model.dtimes)
                dyn_layer_ks.extend(model.layer_ks)
                messages.append({
                    "role": "assistant",
                    "content": output
                })
            # torch.cuda.empty_cache()
            choices.append({"index": i, "turns": turns, "idxs": idxs, "new_tokens": new_tokens, "wall_time": wall_time,"pre_num":pre_num,"dyn_tokens":dyn_tokens,"dyn_depths":dyn_depths,"dtimes":dtimes,"dyn_layer_ks":dyn_layer_ks})

        # Dump answers
        os.makedirs(os.path.dirname(answer_file), exist_ok=True)
        with open(os.path.expanduser(answer_file), "a") as fout:
            ans_json = {
                "question_id": question["question_id"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_id,
                "choices": choices,
                "tstamp": time.time(),
            }
            fout.write(json.dumps(ans_json,ensure_ascii=False) + "\n")
    if args.log_actions:
        json.dump(_rec, open(args.log_actions, "w"))
    if len(model.accept_length)!=0:
            print("Average accepth length",sum(model.accept_length)/len(model.accept_length))
    if len(model.dyn_tokens)!=0:
        print("Dyn total tokens",sum(model.dyn_tokens)/len(model.dyn_tokens))

def reorg_answer_file(answer_file):
    """Sort by question id and de-duplication"""
    answers = {}
    with open(answer_file, "r") as fin:
        for l in fin:
            qid = json.loads(l)["question_id"]
            answers[qid] = l

    qids = sorted(list(answers.keys()))
    with open(answer_file, "w",encoding="utf-8") as fout:
        for qid in qids:
            fout.write(answers[qid])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ea-model-path",
        type=str,
        default="AngelSlim/Qwen3-14B_eagle3",
        help="The path to the weights. This can be a local folder or a Hugging Face repo ID.",
    )
    parser.add_argument("--base-model-path", type=str, default="Qwen/Qwen3-14B",
                        help="1")
    parser.add_argument(
        "--load-in-8bit", action="store_false", help="Use 8-bit quantization"
    )
    parser.add_argument("--model-id", type=str, default="qwen3")
    parser.add_argument(
        "--bench-name",
        type=str,
        default="gsm8k",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        default=0,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument(
        "--question-end", type=int,default=80, help="A debug option. The end index of questions."
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument(
        "--max-new-token",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--total-token",
        type=int,
        default=60,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="The maximum number of new generated tokens.",
    )

    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="The number of GPUs per model.",
    )
    parser.add_argument(
        "--num-gpus-total", type=int, default=1, help="The total number of GPUs."
    )
    parser.add_argument(
        "--max-gpu-memory",
        type=str,
        help="Maxmum GPU memory used for model weights per GPU.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--tree-choices",
        type=str,
        default="mc_sim_7b_63",
    )
    parser.add_argument("--use_dyn_depth", action="store_true")
    parser.add_argument("--use_dyn_token", action="store_true")
    parser.add_argument("--use_dyn_width", action="store_true")
    parser.add_argument("--use_dyn_joint", action="store_true")
    parser.add_argument("--joint_model",type=str,default="")
    parser.add_argument("--ddd", action="store_true", help="Dynamic Depth Decoding baseline (no learned policy)")
    parser.add_argument("--width_map", type=int, nargs="+", default=None, help="width actions the joint policy was trained with (default 0..100 step 10)")
    parser.add_argument("--size_map", type=int, nargs="+", default=None, help="size actions the joint policy was trained with (default 25 50 60 ... 200)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_actions", type=str, default=None, help="save the joint policy width/size decisions (in call order) to this json")
    parser.add_argument("--replay_actions", type=str, default=None, help="replay decisions saved with --log_actions instead of running the policies")
    parser.add_argument("--no_pipeline", action="store_true", help="width policy decides each layer from its own scores, without one-layer-ahead overlap")
    parser.add_argument("--eager", action="store_true", help="run joint policy eagerly without CUDA graph or pipeline overlap (exact same trees)")
    parser.add_argument("--fast_sys", action="store_true", help="enable Opt1+2+3 system optimizations (zero-copy verify + fast tree mask + Static-KV draft graph) for any baseline/method")
    parser.add_argument("--no_draft_graph", action="store_true", help="disable Static-KV draft CUDA graph (for ablation)")
    parser.add_argument("--ablate", choices=["V", "W", "D", "VD"], default=None, help="switch joint-policy agents off: V = size only, W = width only, D = width stop-or-10 only, VD = size + width stop-or-10")
    parser.add_argument("--token_model",type=str,default="")
    parser.add_argument("--depth_model",type=str,default="")
    parser.add_argument("--width_model",type=str,default="")
    parser.add_argument(
        "--use_rl",
        type=bool,
        default=False,
    )
    parser.add_argument("--dyn_depth_type",type=str,default="")
    parser.add_argument(
        "--skip-mixed",
        action="store_true",
        help="Exclude prompts that appear in the mixed training set (eagle/data/mixed/question.jsonl).",
    )
    args = parser.parse_args()

    args.skip_mixed_ids = set()
    if args.skip_mixed:
        mixed_file = f"{parent_dir}/data/mixed/question.jsonl"
        if os.path.exists(mixed_file):
            with open(mixed_file) as _mf:
                for _line in _mf:
                    _entry = json.loads(_line)
                    if _entry.get("source") == args.bench_name:
                        args.skip_mixed_ids.add(_entry["question_id"])
            print(f"Skipping {len(args.skip_mixed_ids)} questions from mixed training set for bench '{args.bench_name}'")

    args.model_id = args.model_id+"-temperature"+str(args.temperature)+"depth-"+str(args.depth)+"token-"+str(args.total_token)+"choices-"+str(args.num_choices)
    if args.use_dyn_token:
        args.model_id = args.model_id +os.path.basename(os.path.dirname(args.token_model))+os.path.basename(args.token_model).split(".")[0]+"token"
    if args.use_dyn_depth:
        args.model_id=args.model_id+os.path.basename(os.path.dirname(args.depth_model))+os.path.basename(args.depth_model).split(".")[0]+"depth"
    if args.use_dyn_width:
        args.model_id=args.model_id+os.path.basename(os.path.dirname(args.width_model))+os.path.basename(args.width_model).split(".")[0]+"width"
    if args.num_gpus_total // args.num_gpus_per_model > 1:
        import ray

        ray.init()

    question_file = f"{parent_dir}/data/{args.bench_name}/question.jsonl"
    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"{args.bench_name}/{args.model_id}.jsonl"

    print(f"Output to {answer_file}")

    run_eval(
        args.base_model_path,
        args.ea_model_path,
        args.model_id,
        question_file,
        args.question_begin,
        args.question_end,
        answer_file,
        args.max_new_token,
        args.num_choices,
        args.num_gpus_per_model,
        args.num_gpus_total,
        args.max_gpu_memory,
        args.temperature,
        args
    )

    reorg_answer_file(answer_file)
