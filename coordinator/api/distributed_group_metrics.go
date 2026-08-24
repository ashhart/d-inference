package api

// Stage 9: telemetry for distributed serving groups.
//
// Every metric here is BOUNDED CARDINALITY. Tags are drawn from closed sets --
// model IDs from the catalog, outcomes and reasons from Go constants, phases
// from the collective enum. Nothing is tagged by group ID, provider ID or
// request ID: a group is short-lived and per-group series would grow without
// limit, which is how a metrics bill and a dashboard both become useless.
//
// The "d_inference." namespace is prepended by datadog.Client.

import (
	"strconv"

	"github.com/eigeninference/d-inference/coordinator/registry"
)

// Metric names (without the namespace prefix).
const (
	// Counter: formation attempts, tagged by outcome.
	metricDistributedFormations = "distributed.group.formations"
	// Gauge: groups currently servable, tagged by model.
	metricDistributedGroupsReady = "distributed.group.ready"
	// Counter: readiness TRANSITIONS, tagged by model. Deliberately a
	// different name from the gauge above: submitting one metric as both a
	// gauge and a count gives it two conflicting types, and whichever the
	// backend registers first silently discards the other.
	metricDistributedBecameReady = "distributed.group.became_ready"
	// Counter: group closes, tagged by reason.
	metricDistributedGroupClose = "distributed.group.close"
	// Histogram: per-collective latency in ms, tagged by phase.
	metricDistributedCollectiveLatency = "distributed.collective.latency"
	// Counter: bounded-wait expiries, tagged by phase.
	metricDistributedDeadlineExceeded = "distributed.collective.deadline_exceeded"
	// Counter: a follower refused a leader's step plan. Should be flat zero;
	// any occurrence is a correctness bug, not load.
	metricDistributedStepDivergence = "distributed.step.divergence"
	// Counter: dispatch decisions, tagged by outcome.
	metricDistributedDispatch = "distributed.dispatch"
	// Gauge: logical capacity contributed by groups, tagged by model.
	metricDistributedLogicalCapacity = "distributed.group.logical_capacity"
)

// Formation outcomes. Closed set: these are the only values ever emitted.
const (
	formationOutcomeFormed        = "formed"
	formationOutcomeGateDenied    = "gate_denied"
	formationOutcomeIncompatible  = "incompatible"
	formationOutcomeNoPartner     = "no_partner"
	formationOutcomeTrustTooLow   = "trust_too_low"
	formationOutcomeManifestError = "manifest_error"
)

// Dispatch outcomes.
const (
	dispatchOutcomeRoutedToGroup = "routed_to_group"
	dispatchOutcomeNoGroup       = "no_group"
	dispatchOutcomeGateDenied    = "gate_denied"
	dispatchOutcomeSealFailed    = "seal_failed"
	dispatchOutcomeTrustTooLow   = "trust_too_low"
)

// recordGroupFormation counts one formation attempt.
func (s *Server) recordGroupFormation(outcome string) {
	s.ddIncr(metricDistributedFormations, []string{"outcome:" + outcome})
}

// recordGroupClose counts one group close.
//
// close_reason=schedule_window_ended is normal operation and must not be
// alerted on; it is counted so drains can be distinguished from faults.
func (s *Server) recordGroupClose(reason registry.GroupCloseReason) {
	s.ddIncr(metricDistributedGroupClose, []string{"reason:" + string(reason)})
}

// recordCollectiveLatency records one collective's wall latency.
func (s *Server) recordCollectiveLatency(phase string, milliseconds float64) {
	s.ddHistogram(metricDistributedCollectiveLatency, milliseconds, []string{"phase:" + phase})
}

// recordCollectiveDeadlineExceeded counts a bounded-wait expiry.
func (s *Server) recordCollectiveDeadlineExceeded(phase string) {
	s.ddIncr(metricDistributedDeadlineExceeded, []string{"phase:" + phase})
}

// recordStepDivergence counts a follower refusing a leader's plan.
//
// Expected to be flat zero. A non-zero value means the two ranks composed
// different batches for the same step.
func (s *Server) recordStepDivergence(model string) {
	s.ddIncr(metricDistributedStepDivergence, []string{"model:" + model})
}

// recordDistributedDispatch counts one dispatch decision.
func (s *Server) recordDistributedDispatch(model, outcome string) {
	s.ddIncr(metricDistributedDispatch, []string{"model:" + model, "outcome:" + outcome})
}

// publishDistributedGauges refreshes the per-model group gauges.
//
// Called on the same cadence as other registry gauges. Emits for the models
// passed in, so a model whose groups have all gone away still reports zero
// rather than going stale at its last non-zero value.
func (s *Server) publishDistributedGauges(models []string) {
	reg := s.registry
	if reg == nil {
		return
	}
	for _, model := range models {
		groups := reg.ServableDistributedGroups(model)
		s.ddGauge(metricDistributedGroupsReady, float64(len(groups)), []string{"model:" + model})
		s.ddGauge(
			metricDistributedLogicalCapacity,
			float64(reg.DistributedCapacityFor(model)),
			[]string{"model:" + model})
	}
}

// distributedGateTags renders a gate decision as bounded tags.
//
// The decision's free-text Reason is deliberately NOT used as a tag: it embeds
// model IDs and version strings and would blow the cardinality budget. It goes
// to logs; only the boolean lands in metrics.
func distributedGateTags(allowed bool) []string {
	return []string{"allowed:" + strconv.FormatBool(allowed)}
}

// AttachDistributedGroupMetrics wires group lifecycle events to the counters.
//
// Without this the emitters above are dead code, and the runbook's dashboard
// stays empty while groups form and fail. It is called once when a group index
// is attached to the registry.
//
// The observer runs on the paths that mutate group state, so it must stay
// cheap: it does counter increments and nothing else.
func (s *Server) AttachDistributedGroupMetrics(idx *registry.DistributedGroupIndex) {
	if idx == nil {
		return
	}
	idx.SetObserver(registry.GroupObserverFunc(func(event registry.GroupEvent) {
		switch event.Kind {
		case registry.GroupEventFormed:
			s.recordGroupFormation(formationOutcomeFormed)
		case registry.GroupEventReady:
			s.ddIncr(metricDistributedBecameReady, []string{"model:" + event.ModelID})
		case registry.GroupEventClosed:
			s.recordGroupClose(event.Reason)
		case registry.GroupEventFailed:
			// A failed group is also a close: operators care that the group
			// stopped serving, and the reason distinguishes it from a drain.
			reason := event.Reason
			if reason == "" {
				reason = registry.GroupCloseMemberLost
			}
			s.recordGroupClose(reason)
		}
	}))
}
