
class DecisionEngine:
    """
    Evaluates candidate model performance and feature drift
    to decide whether canary deployment should continue.
    """

    def __init__(
        self,
        max_drift_score=0.10,
        min_precision=0.50,
        min_recall=0.70,
        max_false_positive_rate=0.01
    ):
        self.max_drift_score = max_drift_score
        self.min_precision = min_precision
        self.min_recall = min_recall
        self.max_false_positive_rate = max_false_positive_rate

    def evaluate(
        self,
        drift_score,
        precision,
        recall,
        false_positive_rate
    ):
        """
        Evaluate Model B and return a deployment decision.
        """

        violations = []

        if drift_score > self.max_drift_score:
            violations.append(
                f"Drift score exceeded: {drift_score:.4f}"
            )

        if precision < self.min_precision:
            violations.append(
                f"Precision below limit: {precision:.4f}"
            )

        if recall < self.min_recall:
            violations.append(
                f"Recall below limit: {recall:.4f}"
            )

        if false_positive_rate > self.max_false_positive_rate:
            violations.append(
                "False positive rate exceeded: "
                f"{false_positive_rate:.4f}"
            )

        if violations:
            return {
                "decision": "ROLLBACK",
                "reason": violations
            }

        return {
            "decision": "CONTINUE",
            "reason": ["All safety conditions passed."]
        }


if __name__ == "__main__":

    engine = DecisionEngine()

    print("\n========== DECISION ENGINE TEST ==========")

    # Scenario 1: Safe deployment
    safe_result = engine.evaluate(
        drift_score=0.03,
        precision=0.84,
        recall=0.83,
        false_positive_rate=0.0003
    )

    print("\nScenario 1: Safe deployment")
    print(safe_result)

    # Scenario 2: Unsafe deployment
    unsafe_result = engine.evaluate(
        drift_score=0.20,
        precision=0.40,
        recall=0.60,
        false_positive_rate=0.03
    )

    print("\nScenario 2: Unsafe deployment")
    print(unsafe_result)
