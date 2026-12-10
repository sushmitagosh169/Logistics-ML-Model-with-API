# Model Card: Logistics Late-Delivery Risk

## Intended use
Educational demonstration of an early-warning classifier for a fictional cold-chain logistics operator.

## Target
`late_delivery`: binary label (1 = late, 0 = on time).

## Data
30,000 synthetic shipment-level rows, generated for this repository. Twelve hub IDs are represented. Data is not real customer or operational data.

## Inputs
Distance, package weight, scheduled delivery duration, UTC-derived calendar features, origin/destination hub, route, vehicle, warehouse, region, traffic and weather.

## Evaluation
Four scikit-learn models are compared with a chronological holdout. A threshold is selected on a validation segment within the training period. Run `python train.py` to generate `models/metrics.json`.

## Known limitations
Synthetic labels and features are generated together; results do not establish real-world accuracy or fairness. No causal claims should be made. The 20% baseline improvement and 300 ms response-time targets require measurement on actual infrastructure and data.

## Human oversight
Treat predictions as decision support. Operations staff should review high-risk shipments and document interventions. Do not automatically penalize drivers or customers based on this score.
