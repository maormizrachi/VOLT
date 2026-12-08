#!/usr/bin/env bash
# Check functions of VOLT's THUNDER regression tests. Every case writes volt_metrics.txt: "check <name> <0|1>"
# lines and a final "pass <0|1>".

REGRESSION_CHECK_MSG=""

check_volt_case() {
    local run_dir="$1"
    local start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics="${run_dir}/volt_metrics.txt"

    for log in "$stdout_log" "$stderr_log"; do
        if [[ -f "$log" ]] && grep -qE "Segmentation fault|terminate called|Aborted|std::bad_alloc" "$log"; then
            REGRESSION_CHECK_MSG="Fatal marker in $(basename "$log"): $(grep -m1 -E "Segmentation fault|terminate called|Aborted|std::bad_alloc" "$log")"
            return 1
        fi
    done
    if [[ ! -s "$metrics" ]] || [[ $(stat -c %Y "$metrics") -lt "$start_epoch" ]]; then
        REGRESSION_CHECK_MSG="volt_metrics.txt missing or not written by this run"
        return 1
    fi
    local checks failed
    checks=$(grep -c '^check ' "$metrics")
    failed=$(awk '$1 == "check" && $3 != "1" { printf "%s ", $2 }' "$metrics")
    if [[ "$(awk '$1 == "pass" { print $2 }' "$metrics")" != "1" ]]; then
        REGRESSION_CHECK_MSG="FAILED: ${failed:-no checks recorded}"
        return 1
    fi
    REGRESSION_CHECK_MSG="PASS (${checks} checks)"
    return 0
}
