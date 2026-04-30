# 4. Hyperparameter Tuning

Hyperparameter tuning examined batch size, learning rate, dropout, and hidden-layer width. The recorded sensitivity experiments show that validation error changes nonlinearly with optimizer step size and model capacity. The best validation-MSE row in the saved tuning table used batch size 256, learning rate 1.0e-03, dropout 0.05, and 128 neurons in the compact sensitivity model, with validation MSE 0.2887. The final production model was trained with 9 hidden neurons, learning rate $7\times10^{-4}$, dropout 0.06, L2 regularisation $3\times10^{-4}$, weight decay $10^{-5}$, batch size 1024, Huber loss, gradient clipping, early stopping, and cosine warm-up scheduling.

The tuning criterion was not only minimum validation loss. For a GMM, the selected model must also produce physically reasonable attenuation and spectral-shape behavior. Excessively large models can reduce training error while generating unstable period-to-period response spectra or unrealistic far-field decay. Too small a model underfits nonlinear site and magnitude interactions. The chosen residual ANN is therefore a bias-variance compromise: sufficient capacity to learn nonlinear ground-motion scaling, but regularized enough to preserve smooth engineering trends.

![Figure 5. Training history of final ANN model.](../ann_outputs/training_curves.png)

![Figure 6. Hyperparameter sensitivity summary.](../ann_outputs/figures/hyperparameter_sensitivity_combined.png)
