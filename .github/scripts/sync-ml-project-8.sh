#!/usr/bin/env bash
# Sync GitHub org project #1 (Vlang ML Roadmap) in vlang-science with issue open/closed state.
# Requires: gh auth with scopes read:project, project
set -euo pipefail

OWNER=vlang-science
PROJECT_NUMBER=1
PROJECT_ID="PVT_kwDOFdXITc4BvKR5"
STATUS_FIELD="PVTSSF_lADOFdXITc4BvKR5zhtLiwA"
DONE_ID="98236657"
IN_PROGRESS_ID="47fc9ee4"
TODO_ID="f75ad846"

# Optional: keep these open issues visible as In Progress on the board
IN_PROGRESS_ISSUES="vlang-science/vtl#63"

echo "Fetching project $PROJECT_NUMBER items for $OWNER..."

cursor="null"
page_items="[]"
while :; do
	if [[ "$cursor" == "null" ]]; then
		after_arg=""
	else
		after_arg=", after: \"$cursor\""
	fi
	resp=$(gh api graphql -f query="
		query {
			organization(login: \"$OWNER\") {
				projectV2(number: $PROJECT_NUMBER) {
					items(first: 100${after_arg}) {
						pageInfo { hasNextPage endCursor }
						nodes {
							id
							content {
								... on Issue {
									number
									state
									repository { nameWithOwner }
								}
							}
						}
					}
				}
			}
		}")
	batch=$(echo "$resp" | jq -c '.data.organization.projectV2.items.nodes')
	page_items=$(jq -cn --argjson a "$page_items" --argjson b "$batch" '$a + $b')
	has_next=$(echo "$resp" | jq -r '.data.organization.projectV2.items.pageInfo.hasNextPage')
	if [[ "$has_next" != "true" ]]; then
		break
	fi
	cursor=$(echo "$resp" | jq -r '.data.organization.projectV2.items.pageInfo.endCursor')
done

count_done=0
count_ip=0
count_todo=0

while IFS='|' read -r item_id num repo state; do
	[[ -z "$num" || "$num" == "null" ]] && continue
	key="${repo}#${num}"

	if [[ "$state" == "CLOSED" ]]; then
		gh project item-edit --id "$item_id" --project-id "$PROJECT_ID" \
			--field-id "$STATUS_FIELD" --single-select-option-id "$DONE_ID" >/dev/null
		echo "Done: $key"
		count_done=$((count_done + 1))
	elif [[ " ${IN_PROGRESS_ISSUES} " == *" ${key} "* ]]; then
		gh project item-edit --id "$item_id" --project-id "$PROJECT_ID" \
			--field-id "$STATUS_FIELD" --single-select-option-id "$IN_PROGRESS_ID" >/dev/null
		echo "In Progress: $key"
		count_ip=$((count_ip + 1))
	else
		gh project item-edit --id "$item_id" --project-id "$PROJECT_ID" \
			--field-id "$STATUS_FIELD" --single-select-option-id "$TODO_ID" >/dev/null
		count_todo=$((count_todo + 1))
	fi
done < <(echo "$page_items" | jq -r '.[] | select(.content.number != null) | "\(.id)|\(.content.number)|\(.content.repository.nameWithOwner)|\(.content.state)"')

echo "Updated: $count_done → Done, $count_ip → In Progress, $count_todo → Todo"
