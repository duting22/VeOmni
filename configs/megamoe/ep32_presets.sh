# Source this file with the SAME preset on every node, before the existing launcher:
#   source configs/megamoe/ep32_presets.sh pull16k_lanes32
# These are EP32 candidates, not a claim of an EP32 optimum.
case "${1:-baseline}" in
    baseline)
        export VEOMNI_MEGAMOE_TUNING='{}' ;;
    baseline_lanes32)
        export VEOMNI_MEGAMOE_TUNING='{"activation_lanes":32}' ;;
    pull4k)
        export VEOMNI_MEGAMOE_TUNING='{"dispatch_mode":"pull"}' ;;
    pull16k)
        export VEOMNI_MEGAMOE_TUNING='{"dispatch_mode":"pull","dispatch_split":16384,"combine_split":16384,"queue_ready_lookahead":8}' ;;
    pull16k_lanes16)
        export VEOMNI_MEGAMOE_TUNING='{"dispatch_mode":"pull","dispatch_split":16384,"combine_split":16384,"queue_ready_lookahead":8,"activation_lanes":16}' ;;
    pull16k_lanes32)
        export VEOMNI_MEGAMOE_TUNING='{"dispatch_mode":"pull","dispatch_split":16384,"combine_split":16384,"queue_ready_lookahead":8,"activation_lanes":32}' ;;
    pull16k_lanes64)
        export VEOMNI_MEGAMOE_TUNING='{"dispatch_mode":"pull","dispatch_split":16384,"combine_split":16384,"queue_ready_lookahead":8,"activation_lanes":64}' ;;
    *)
        printf '%s\n' "Unknown MegaMoE preset: $1" >&2
        return 1 ;;
esac
printf 'VEOMNI_MEGAMOE_TUNING=%s\n' "$VEOMNI_MEGAMOE_TUNING"
