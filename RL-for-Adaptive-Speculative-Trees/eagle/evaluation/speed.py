import json
import numpy as np
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# If True, exclude prompts whose question_id appears in the mixed dataset
EXCLUDE_MIXED = False

mixed_question_ids = set()
if EXCLUDE_MIXED:
    with open("eagle/data/mixed/question.jsonl", "r") as f:
        for line in f:
            mixed_question_ids.add(json.loads(line)["question_id"])

datasets = ["mt_bench", "gsm8k", "humaneval"]
# datasets = ["mt_bench", "gsm8k", "humaneval"]
models = [
    # "llama3p18brebuttal-temperature0.0depth-8token-60choices-1.jsonl",
    # "llama3p18brebuttal-temperature0.0depth-12token-60choices-1.jsonl",
    # "llama3p18brebuttal-temperature0.0depth-12token-60choices-1test1ppo_speculative_decoder_controller_step_920000width.jsonl",
    # "llama3p18brebuttal-temperature0.0depth-12token-60choices-1test4ppo_speculative_decoder_controller_step_900000width.jsonl",
    # "llama3p18brebuttal-temperature0.0depth-8token-60choices-1Actions4_LastLayerPathProbs_ShareGPT328_depth8ppo_speculative_decoder_controller_step_730000width",
    # "llama3p18brebuttal-temperature0.0depth-12token-60choices-1Actions4_LastLayerPathProbs_ShareGPT328_depth12ppo_speculative_decoder_controller_v1_single_actionwidth"
    # "llama3p18brebuttal-temperature0.0depth-8token-60choices-1Actions4_LastLayerPathProbs_Alpaca_depth8ppo_speculative_decoder_controller_step_920000width",
    # "llama3p18btest2-temperature0.0depth-9token-60choices-1new_testppo_speculative_decoder_controller_step_540000width.jsonl",
    # "llama3p18btest-temperature0.0depth-9token-60choices-1new_testppo_speculative_decoder_controller_step_540000width.jsonl",
    # "llama3p18btest7-temperature0.0depth-11token-100choices-1.jsonl",
    # # "llama3p18btest10-temperature0.0depth-11token-100choices-1runbackppo_speculative_decoder_controller_step_40000width.jsonl",
    # "test.jsonl",
    # "test3.jsonl"
    # "latest_test11.jsonl",
    # "joint_mappo_step_50000.jsonl",
    "eagle3_d8_k10_t60.jsonl",
    # "eagle3_d7_k10_t60.jsonl",
    # "policy_d6.jsonl",
    # "policy_d5.jsonl",
    # "policy_new.jsonl",
    "policy_new2.jsonl",
    # "eagle3_d11_k50_t200.jsonl",  # config differs between mt_bench and gsm8k runs
    # "eagle3_d7_k50_t125.jsonl",
    # "joint_mappo_step_50000_delayed_decision.jsonl",
    # "joint_mappo_step_50000_interleaved.jsonl",
    # "joint_mappo_step_50000_full.jsonl",
    # "a100_joint_mappo_step_50000.jsonl",
    # "a100_eagle3_d8_k10_t60.jsonl",
    # # "llama3p18btest7-temperature0.0depth-11token-100choices-1new_test2ppo_speculative_decoder_controller_step_60000width.jsonl",
    # "llama3p18btest7-temperature0.0depth-11token-100choices-1new_test2ppo_speculative_decoder_controller_step_140000width.jsonl",
    # "llama3p18btest8-temperature0.0depth-11token-100choices-1new_test2ppo_speculative_decoder_controller_step_140000width.jsonl",
    # "llama3p18btest8-temperature0.0depth-11token-100choices-1new_test3ppo_speculative_decoder_controller_step_100000width.jsonl"

]


for model in models:
    als = []
    print(model)
    speeds0 = []
    speedups = []
    for dataset in datasets:
        print(f"=== Dataset: {dataset} ===")

        # jsonl_file_base = f"misc/results/{dataset}/llama3p18b-baserebuttal-temperature-0.0.jsonl"
        # jsonl_file_base = f"results_h100/{dataset}/baseline_llama3.1_8b.jsonl"
        # only mt_bench has a baseline run; non-speculative tok/s is stable across prompts, so reuse it for all datasets
        jsonl_file_base = "results/mt_bench/baseline.jsonl"
        # jsonl_file_base = f"results/{dataset}/baseline.jsonl"
        # jsonl_file_base = "results/humaneval/baseline.jsonl"
        # jsonl_file =  f"results2/{dataset}/{model}"
        # jsonl_file =  f"results_h100/{dataset}/{model}"
        jsonl_file =  f"results/{dataset}/{model}"

        data = []
        with open(jsonl_file, 'r', encoding='utf-8') as file:
            for line in file:
                json_obj = json.loads(line)
                data.append(json_obj)

        speeds_all = []
        accept_lens=[]
        for datapoint in data:
            if EXCLUDE_MIXED and datapoint.get("question_id") in mixed_question_ids:
                continue
            tokens = sum(datapoint["choices"][0]['new_tokens'])
            times = sum(datapoint["choices"][0]['wall_time'])
            
            accept_lens.extend(datapoint["choices"][0].get('pre_num', []))
            speeds_all.append(tokens / times)  # wall_time is the full end-to-end time

        if True:  # recompute per dataset: each dataset has its own baseline file
            data = []
            with open(jsonl_file_base, 'r', encoding='utf-8') as file:
                for line in file:
                    json_obj = json.loads(line)
                    data.append(json_obj)

            total_time = 0
            total_token = 0
            speeds0 = []
            for datapoint in data:
                if EXCLUDE_MIXED and datapoint.get("question_id") in mixed_question_ids:
                    continue
                answer = datapoint["choices"][0]['turns']
                tokens = sum(len(tokenizer(i).input_ids) - 1 for i in answer)
                times = sum(datapoint["choices"][0]['wall_time'])
                speeds0.append(tokens / times)
                total_time += times
                total_token += tokens

        print(f"=== {dataset} ===")
        speedups.append(np.mean(speeds_all) / np.mean(speeds0))
        print("Speedup:", speedups[-1])
        print("Tokens/s (baseline):", np.mean(speeds0))
        print("Tokens/s:", np.mean(speeds_all))
        print("EAL",sum(accept_lens)/len(accept_lens))
        als.append(sum(accept_lens)/len(accept_lens))
    
    print(f"=== Average over all Datasets ===")
    print("Speedup:", np.mean(speedups), "AL:", np.mean(als))
    

