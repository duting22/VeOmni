# See docs/design/op_selection.md for preset usage and tuning guidance.
case "${1:-baseline}" in
    baseline)
        export VEOMNI_MEGAMOE_TUNING='{}' ;;
    baseline_lanes16)
        export VEOMNI_MEGAMOE_TUNING='{"activation_lanes":16}' ;;
    baseline_lanes32)
        export VEOMNI_MEGAMOE_TUNING='{"activation_lanes":32}' ;;
    baseline_lanes64)
        export VEOMNI_MEGAMOE_TUNING='{"activation_lanes":64}' ;;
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
