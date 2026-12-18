# qbegin <answer_file.tmp> <bench>: prints "--question-begin N" when a killed run left N answered questions in the
# partial answer file, so that a rerun appends the rest instead of starting over. Questions are answered in file
# order, so the distinct question ids in the file are the first N; a truncated last line and duplicates from earlier
# restarts are dropped (reorg_answer_file de-duplicates by question id anyway). N is capped below the number of
# questions because the generators index questions[0] for warm-up.
qbegin() {
    [ -s "$1" ] || return 0
    ${PY:-python} -c "
import json, sys
p, bench = sys.argv[1], sys.argv[2]; seen = {}
for l in open(p):
    try: seen.setdefault(json.loads(l)['question_id'], l)
    except Exception: break
open(p, 'w').writelines(seen.values())
n = min(len(seen), sum(1 for l in open(f'eagle/data/{bench}/question.jsonl') if l.strip()) - 1)
print(f'--question-begin {n}' if n > 0 else '')" "$1" "$2"
}
