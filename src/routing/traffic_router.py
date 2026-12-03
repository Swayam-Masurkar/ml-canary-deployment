
import numpy as np


class TrafficRouter:

    def __init__(self, canary_percentage=10, random_state=42):

        self.canary_percentage = canary_percentage
        self.rollback_triggered = False

        self.rng = np.random.default_rng(random_state)

        self.validate_percentage(canary_percentage)

    def validate_percentage(self, percentage):

        if not isinstance(percentage, (int, float)):
            raise ValueError("Percentage must be a number.")

        if not 0 <= percentage <= 100:
            raise ValueError("Percentage must be between 0 and 100.")

    def set_canary_percentage(self, percentage):

        self.validate_percentage(percentage)
        self.canary_percentage = percentage

    def trigger_rollback(self):

        self.rollback_triggered = True
        print("ROLLBACK TRIGGERED: All traffic routed to Model A.")

    def reset_rollback(self):

        self.rollback_triggered = False
        print("Rollback reset. Canary deployment is enabled.")

    def route_batch(self, batch_size):

        if batch_size < 0:
            raise ValueError("Batch size cannot be negative.")

        # Default: route everything to Model A
        assignments = np.full(batch_size, "A", dtype=object)

        # Stop canary traffic if rollback is active
        if self.rollback_triggered:
            return assignments.tolist()

        # Calculate exact number of Model B transactions
        canary_count = round(
            batch_size * self.canary_percentage / 100
        )

        # Randomly select transactions for Model B
        if canary_count > 0:
            selected_indices = self.rng.choice(
                batch_size,
                size=canary_count,
                replace=False
            )

            assignments[selected_indices] = "B"

        return assignments.tolist()


if __name__ == "__main__":

    router = TrafficRouter(canary_percentage=10)

    # Simulate 1000 incoming transactions
    assignments = router.route_batch(1000)

    print("\n--- Traffic Distribution ---")
    print("Model A:", assignments.count("A"))
    print("Model B:", assignments.count("B"))

    # Test rollback
    router.trigger_rollback()

    rollback_assignments = router.route_batch(1000)

    print("\n--- After Rollback ---")
    print("Model A:", rollback_assignments.count("A"))
    print("Model B:", rollback_assignments.count("B"))
