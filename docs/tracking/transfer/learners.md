# Four ways to correct the same endpoint

These choices were fixed before fitting or scoring the 2019 data. The [experiment protocol](protocol.md) defines the calendar splits and which corrections can be recommended.

Every method predicts the vector **reference position minus physical forecast** in the forecast's radial, along-track and cross-track axes, in metres. Adding that vector to the physical endpoint gives the corrected position. The two regressions receive the same twelve ordered five-minute feature rows from the preceding hour. Only the January–June Sentinel-3A training blocks set their parameters.

| Model | Fit |
| --- | --- |
| Physics | Always add zero. |
| Mean | Add the three-component arithmetic mean of the training residuals. |
| Ridge | Share a per-feature mean and population standard deviation across all training bins. Floor the scale at `1e-8`, standardize, and clip to ±6. Flatten the twelve bins, divide by `sqrt(12)`, and center each resulting column on training. Fit a free intercept and minimize mean squared vector error plus λ times the sum of squared coefficients. Try λ = 1, 0.1, 0.01, 0.001. Retain the lowest July 3D RMS, with the larger penalty winning an exact tie. |
| GRU | Give the same standardized, clipped sequence to a single forward GRU with 16 hidden units and zero initial state. Concatenate the last hidden state and the means of the twelve input vectors. A linear readout returns three components; its weights and bias start at zero. Center the targets on their training mean and divide by one scalar: the RMS of all centered components, floored at `1e-8`. This preserves the physical loss's relative axis weights. |

Train the GRU on CPU in float32 with PyTorch's default GRU initialization, seeds **20191, 20192 and 20193**, and a separately seeded shuffle for each replicate. Use 48 epochs, batches of 48, and AdamW (learning rate 0.003, weight decay 0.01, other settings at defaults). Minimize componentwise mean squared error, clip the total gradient norm at 1, and keep the final epoch. No early stopping, validation gradient or blending with the linear model. Average the three predictions equally.

Cap the length of either regression's final correction at the training residual norms' 95th percentile (linear quantile), preserving direction. Score all reference errors at their original size. July chooses among physics, mean, selected ridge and GRU by lowest 3D RMS, in that order on an exact tie. August sets error radii separately.

`transfer_models.fit(x, y, val_x, val_y, output)` writes `transfer-weights.npz` and `learners.json` and returns the latter's contents. Each input batch has shape `(origins, 12, features)`; training and validation targets have shape `(origins, 3)`. `predict(x, output)` checks the weight file's SHA-256 and returns all four corrections, keyed by `physics`, `mean`, `ridge` and `gru`. Replay requires only NumPy and SciPy.
