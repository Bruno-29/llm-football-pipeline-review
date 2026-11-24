#!/bin/zsh
# Deviation 14: archive and re-judge every response to B1-2, B2-2 and D2 (both judges).
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
A=results/judge/_archive_pre_shootout_note
mkdir -p $A
for p in $(cat results/raw/_rejudge_packets.txt); do
  for d in results/judge/*/; do
    b=$(basename $d); [[ $b == _archive* ]] && continue
    mkdir -p $A/$b
    mv $d/${p}__*.json $A/$b/ 2>/dev/null
  done
done
echo "archived: $(find $A -name '*.json' | wc -l)"
for role in final ext_authority ext_tier2; do
  uv run python -m football_review.judge label --role $role
  uv run python -m football_review.judge label --role $role --model claude-fable-5-2
done
echo REJUDGE-DONE
