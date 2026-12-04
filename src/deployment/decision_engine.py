from src.deployment.rollback_logger import RollbackLogger
from src.routing.traffic_router import TrafficRouter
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


    
    def execute_decision(
        self,
        router,
        drift_score,
        precision,
        recall,
        false_positive_rate
    ):
        """Evaluate metrics and execute the deployment decision."""

        result = self.evaluate(
            drift_score=drift_score,
            precision=precision,
            recall=recall,
            false_positive_rate=false_positive_rate
        )

        if result["decision"] == "ROLLBACK":

            # Capture traffic allocation before rollback.
            traffic_before = {
                "A": 100 - router.canary_percentage,
                "B": router.canary_percentage
            }

            # Trigger actual rollback.
            router.trigger_rollback()

            # Record traffic allocation after rollback.
            traffic_after = {
                "A": 100,
                "B": 0
            }

            # Automatically record rollback event.
            logger = RollbackLogger()

            logger.log_rollback(
                drift_score=drift_score,
                precision=precision,
                recall=recall,
                false_positive_rate=false_positive_rate,
                reasons=result["reason"],
                traffic_before=traffic_before,
                traffic_after=traffic_after
            )

        return result



if __name__ == "__main__":

    print("\n========== AUTOMATIC ROLLBACK TEST ==========")

    # Create a traffic router with 10% canary traffic.
    router = TrafficRouter(canary_percentage=10)

    engine = DecisionEngine()

    # -----------------------------------
    # SCENARIO 1: SAFE DEPLOYMENT
    # -----------------------------------

    print("\nScenario 1: Safe deployment")

    safe_result = engine.execute_decision(
        router=router,
        drift_score=0.03,
        precision=0.84,
        recall=0.83,
        false_positive_rate=0.0003
    )

    print("Decision:", safe_result["decision"])

    assignments = router.route_batch(1000)

    print("Model A traffic:", assignments.count("A"))
    print("Model B traffic:", assignments.count("B"))

    # -----------------------------------
    # SCENARIO 2: UNSAFE DEPLOYMENT
    # -----------------------------------

    print("\nScenario 2: Unsafe deployment")

    unsafe_result = engine.execute_decision(
        router=router,
        drift_score=0.20,
        precision=0.40,
        recall=0.60,
        false_positive_rate=0.03
    )

    print("Decision:", unsafe_result["decision"])
    print("Reasons:", unsafe_result["reason"])

    assignments = router.route_batch(1000)

    print("Model A traffic:", assignments.count("A"))
    print("Model B traffic:", assignments.count("B"))
