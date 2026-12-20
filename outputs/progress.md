# 実行の進捗

| track | complete | not_run |
| --- | --- | --- |
| ablation | 0 | 23 |
| common_comparison | 88 | 0 |
| common_extended | 0 | 20 |
| paper_reproduction | 159 | 14 |

| track | run | method | model_config | power_dbm | papers | status | learned | learned_margin | stop_reason | epochs | selected_lr | val_q_db | test_q_db | test_ber | reload_ok | error | original_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ablation | masked_b32__p+3.0dBm | learned | masked_transformer | 3 | 5 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | nomask_b32__p+3.0dBm | learned | masked_transformer | 3 | 5 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | masked_b64__p+3.0dBm | learned | masked_transformer | 3 | 5 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | nomask_b64__p+3.0dBm | learned | masked_transformer | 3 | 5 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | nleformer_standard__p+3.0dBm | learned | nleformer_standard | 3 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | nleformer_gqa_only__p+3.0dBm | learned | nleformer_gqa | 3 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | nleformer_effn_only__p+3.0dBm | learned | nleformer_effn | 3 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | performer_l128__p+3.0dBm | learned | performer_l128 | 3 | 8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | performer_l512__p+3.0dBm | learned | performer_l512 | 3 | 8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | transformer_l128__p+3.0dBm | learned | transformer_l128 | 3 | 8,4 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | transformer_l512__p+3.0dBm | learned | transformer_l512 | 3 | 8,4 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | performer_m16__p+3.0dBm | learned | performer_m16 | 3 | 8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | performer_m256__p+3.0dBm | learned | performer_m256 | 3 | 8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | preformer_l0_1__p+3.0dBm | learned | preformer_l0_1 | 3 | 9 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | preformer_l0_16__p+3.0dBm | learned | preformer_l0_16 | 3 | 9 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | preformer_predictive__p+3.0dBm | learned | preformer_predictive | 3 | 9 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | bilstm_right0__p+3.0dBm | learned | bilstm | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | bilstm_right16__p+3.0dBm | learned | bilstm | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | bilstm_right32__p+3.0dBm | learned | bilstm | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | transformer_seed1__p+3.0dBm | learned | transformer | 3 | 4 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | transformer_seed2__p+3.0dBm | learned | transformer | 3 | 4 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | mlp_seed1__p+3.0dBm | learned | mlp | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| ablation | mlp_seed2__p+3.0dBm | learned | mlp | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| common_comparison | dsp_only__p-3.0dBm | dsp_only |  | -3 |  | complete |  |  |  |  |  | 9.79 | 9.785 | 0.001017 |  |  |  |
| common_comparison | dsp_only__p-2.0dBm | dsp_only |  | -2 |  | complete |  |  |  |  |  | 10.44 | 10.45 | 0.0004361 |  |  |  |
| common_comparison | dsp_only__p-1.0dBm | dsp_only |  | -1 |  | complete |  |  |  |  |  | 10.83 | 10.77 | 0.0002737 |  |  |  |
| common_comparison | dsp_only__p+0.0dBm | dsp_only |  | 0 |  | complete |  |  |  |  |  | 10.64 | 10.66 | 0.0003239 |  |  |  |
| common_comparison | dsp_only__p+1.0dBm | dsp_only |  | 1 |  | complete |  |  |  |  |  | 10.15 | 10.19 | 0.0006153 |  |  |  |
| common_comparison | dsp_only__p+2.0dBm | dsp_only |  | 2 |  | complete |  |  |  |  |  | 9.251 | 9.249 | 0.001864 |  |  |  |
| common_comparison | dsp_only__p+3.0dBm | dsp_only |  | 3 |  | complete |  |  |  |  |  | 8.082 | 8.053 | 0.005748 |  |  |  |
| common_comparison | dsp_only__p+4.0dBm | dsp_only |  | 4 |  | complete |  |  |  |  |  | 6.737 | 6.663 | 0.01564 |  |  |  |
| common_comparison | dsp_only__p+5.0dBm | dsp_only |  | 5 |  | complete |  |  |  |  |  | 5.079 | 5.189 | 0.03458 |  |  |  |
| common_comparison | dsp_only__p+6.0dBm | dsp_only |  | 6 |  | complete |  |  |  |  |  | 3.522 | 3.521 | 0.06683 |  |  |  |
| common_comparison | dsp_only__p+7.0dBm | dsp_only |  | 7 |  | complete |  |  |  |  |  | 1.823 | 1.806 | 0.1091 |  |  |  |
| common_comparison | linear__p-3.0dBm | linear |  | -3 |  | complete |  |  |  |  |  | 9.787 | 9.783 | 0.00102 |  |  |  |
| common_comparison | linear__p-2.0dBm | linear |  | -2 |  | complete |  |  |  |  |  | 10.45 | 10.45 | 0.0004341 |  |  |  |
| common_comparison | linear__p-1.0dBm | linear |  | -1 |  | complete |  |  |  |  |  | 10.82 | 10.77 | 0.0002737 |  |  |  |
| common_comparison | linear__p+0.0dBm | linear |  | 0 |  | complete |  |  |  |  |  | 10.64 | 10.66 | 0.0003239 |  |  |  |
| common_comparison | linear__p+1.0dBm | linear |  | 1 |  | complete |  |  |  |  |  | 10.15 | 10.19 | 0.0006172 |  |  |  |
| common_comparison | linear__p+2.0dBm | linear |  | 2 |  | complete |  |  |  |  |  | 9.245 | 9.251 | 0.001861 |  |  |  |
| common_comparison | linear__p+3.0dBm | linear |  | 3 |  | complete |  |  |  |  |  | 8.084 | 8.049 | 0.005767 |  |  |  |
| common_comparison | linear__p+4.0dBm | linear |  | 4 |  | complete |  |  |  |  |  | 6.735 | 6.661 | 0.01566 |  |  |  |
| common_comparison | linear__p+5.0dBm | linear |  | 5 |  | complete |  |  |  |  |  | 5.078 | 5.189 | 0.03457 |  |  |  |
| common_comparison | linear__p+6.0dBm | linear |  | 6 |  | complete |  |  |  |  |  | 3.523 | 3.524 | 0.06675 |  |  |  |
| common_comparison | linear__p+7.0dBm | linear |  | 7 |  | complete |  |  |  |  |  | 1.837 | 1.811 | 0.109 |  |  |  |
| common_comparison | dbp_ideal__p-3.0dBm | dbp |  | -3 | 7 | complete |  |  |  |  |  | 10.13 | 10.1 | 0.000694 |  |  |  |
| common_comparison | dbp_ideal__p-2.0dBm | dbp |  | -2 | 7 | complete |  |  |  |  |  | 11.02 | 11.08 | 0.0001718 |  |  |  |
| common_comparison | dbp_ideal__p-1.0dBm | dbp |  | -1 | 7 | complete |  |  |  |  |  | 12.04 | 11.98 | 3.544e-05 |  |  |  |
| common_comparison | dbp_ideal__p+0.0dBm | dbp |  | 0 | 7 | complete |  |  |  |  |  | 13.28 | 13 | 3.938e-06 |  |  |  |
| common_comparison | dbp_ideal__p+1.0dBm | dbp |  | 1 | 7 | complete |  |  |  |  |  | 13.55 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+2.0dBm | dbp |  | 2 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+3.0dBm | dbp |  | 3 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+4.0dBm | dbp |  | 4 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+5.0dBm | dbp |  | 5 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+6.0dBm | dbp |  | 6 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_ideal__p+7.0dBm | dbp |  | 7 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| common_comparison | dbp_1step_filtered__p-3.0dBm | dbp |  | -3 | 1 | complete |  |  |  |  |  | 10.07 | 10.05 | 0.0007334 |  |  |  |
| common_comparison | dbp_1step_filtered__p-2.0dBm | dbp |  | -2 | 1 | complete |  |  |  |  |  | 10.95 | 10.98 | 0.0001998 |  |  |  |
| common_comparison | dbp_1step_filtered__p-1.0dBm | dbp |  | -1 | 1 | complete |  |  |  |  |  | 11.79 | 11.87 | 4.43e-05 |  |  |  |
| common_comparison | dbp_1step_filtered__p+0.0dBm | dbp |  | 0 | 1 | complete |  |  |  |  |  | 12.76 | 12.73 | 7.383e-06 |  |  |  |
| common_comparison | dbp_1step_filtered__p+1.0dBm | dbp |  | 1 | 1 | complete |  |  |  |  |  | 13.28 | 13.28 | 1.969e-06 |  |  |  |
| common_comparison | dbp_1step_filtered__p+2.0dBm | dbp |  | 2 | 1 | complete |  |  |  |  |  | 13.12 | 13.39 | 1.477e-06 |  |  |  |
| common_comparison | dbp_1step_filtered__p+3.0dBm | dbp |  | 3 | 1 | complete |  |  |  |  |  | 13.55 | 13.39 | 1.477e-06 |  |  |  |
| common_comparison | dbp_1step_filtered__p+4.0dBm | dbp |  | 4 | 1 | complete |  |  |  |  |  | 12.83 | 12.91 | 4.922e-06 |  |  |  |
| common_comparison | dbp_1step_filtered__p+5.0dBm | dbp |  | 5 | 1 | complete |  |  |  |  |  | 11.89 | 11.86 | 4.479e-05 |  |  |  |
| common_comparison | dbp_1step_filtered__p+6.0dBm | dbp |  | 6 | 1 | complete |  |  |  |  |  | 10.55 | 10.59 | 0.0003588 |  |  |  |
| common_comparison | dbp_1step_filtered__p+7.0dBm | dbp |  | 7 | 1 | complete |  |  |  |  |  | 8.94 | 8.9 | 0.002667 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p-3.0dBm | dbp |  | -3 |  | complete |  |  |  |  |  | 10.07 | 10.04 | 0.0007477 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p-2.0dBm | dbp |  | -2 |  | complete |  |  |  |  |  | 10.96 | 10.97 | 0.0002018 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p-1.0dBm | dbp |  | -1 |  | complete |  |  |  |  |  | 11.77 | 11.81 | 4.873e-05 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+0.0dBm | dbp |  | 0 |  | complete |  |  |  |  |  | 12.61 | 12.65 | 8.86e-06 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+1.0dBm | dbp |  | 1 |  | complete |  |  |  |  |  | 13.12 | 13.39 | 1.477e-06 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+2.0dBm | dbp |  | 2 |  | complete |  |  |  |  |  | 13.55 | 13.28 | 1.969e-06 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+3.0dBm | dbp |  | 3 |  | complete |  |  |  |  |  | 13.12 | 13.28 | 1.969e-06 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+4.0dBm | dbp |  | 4 |  | complete |  |  |  |  |  | 12.45 | 12.5 | 1.231e-05 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+5.0dBm | dbp |  | 5 |  | complete |  |  |  |  |  | 11.23 | 11.36 | 0.0001078 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+6.0dBm | dbp |  | 6 |  | complete |  |  |  |  |  | 9.823 | 9.78 | 0.001024 |  |  |  |
| common_comparison | dbp_1step_unfiltered__p+7.0dBm | dbp |  | 7 |  | complete |  |  |  |  |  | 7.837 | 7.829 | 0.00689 |  |  |  |
| common_comparison | mlp__p+0.0dBm | learned | mlp | 0 | 2,1 | complete | True | 0.005572 | early_stopping | 26 | 0.001 | 10.59 | 10.62 | 0.0003426 | True |  |  |
| common_comparison | mlp__p+3.0dBm | learned | mlp | 3 | 2,1 | complete | True | 0.04646 | early_stopping | 35 | 0.001 | 7.969 | 7.93 | 0.006354 | True |  |  |
| common_comparison | mlp__p+6.0dBm | learned | mlp | 6 | 2,1 | complete | True | 0.151 | early_stopping | 24 | 0.003 | 3.277 | 3.29 | 0.07207 | True |  |  |
| common_comparison | triplet_nn__p+0.0dBm | learned | triplet_nn | 0 | 1 | complete | True | 0.2494 | max_epochs | 100 | 0.003 | 11.82 | 11.98 | 3.593e-05 | True |  |  |
| common_comparison | triplet_nn__p+3.0dBm | learned | triplet_nn | 3 | 1 | complete | True | 0.5062 | early_stopping | 84 | 0.003 | 10.61 | 10.61 | 0.000345 | True |  |  |
| common_comparison | triplet_nn__p+6.0dBm | learned | triplet_nn | 6 | 1 | complete | True | 0.584 | early_stopping | 82 | 0.003 | 6.467 | 6.449 | 0.01782 | True |  |  |
| common_comparison | cnn__p+0.0dBm | learned | cnn | 0 | 3 | complete | True | 0.2542 | max_epochs | 100 | 0.003 | 10.68 | 10.73 | 0.0002899 | True |  |  |
| common_comparison | cnn__p+3.0dBm | learned | cnn | 3 | 3 | complete | True | 0.3603 | max_epochs | 100 | 0.003 | 8.545 | 8.495 | 0.003918 | True |  |  |
| common_comparison | cnn__p+6.0dBm | learned | cnn | 6 | 3 | complete | True | 0.3414 | max_epochs | 100 | 0.003 | 4.071 | 4.064 | 0.05518 | True |  |  |
| common_comparison | bilstm__p+0.0dBm | learned | bilstm | 0 | 2 | complete | True | 0.3868 | time_limit | 68 | 0.001 | 10.99 | 11.03 | 0.0001851 | True |  |  |
| common_comparison | bilstm__p+3.0dBm | learned | bilstm | 3 | 2 | complete | True | 0.5292 | time_limit | 73 | 0.001 | 10.65 | 10.62 | 0.0003431 | True |  |  |
| common_comparison | bilstm__p+6.0dBm | learned | bilstm | 6 | 2 | complete | True | 0.652 | time_limit | 72 | 0.003 | 6.874 | 6.853 | 0.01386 | True |  |  |
| common_comparison | cnn_bilstm__p+0.0dBm | learned | cnn_bilstm | 0 | 3 | complete | True | 0.008588 | early_stopping | 19 | 0.0003 | 10.62 | 10.63 | 0.0003382 | True |  |  |
| common_comparison | cnn_bilstm__p+3.0dBm | learned | cnn_bilstm | 3 | 3 | complete | True | 0.6358 | time_limit | 52 | 0.003 | 10.31 | 10.27 | 0.0005508 | True |  |  |
| common_comparison | cnn_bilstm__p+6.0dBm | learned | cnn_bilstm | 6 | 3 | complete | True | 0.678 | early_stopping | 42 | 0.003 | 7.271 | 7.285 | 0.01035 | True |  |  |
| common_comparison | transformer__p+0.0dBm | learned | transformer | 0 | 4 | complete | True | 0.9716 | max_epochs | 100 | 0.003 | 10.64 | 10.68 | 0.0003145 | True |  |  |
| common_comparison | transformer__p+3.0dBm | learned | transformer | 3 | 4 | complete | True | 0.4197 | max_epochs | 100 | 0.001 | 8.201 | 8.157 | 0.005268 | True |  |  |
| common_comparison | transformer__p+6.0dBm | learned | transformer | 6 | 4 | complete | True | 0.6837 | max_epochs | 100 | 0.003 | 5.679 | 5.683 | 0.02719 | True |  |  |
| common_comparison | masked_transformer__p+0.0dBm | learned | masked_transformer | 0 | 5 | complete | True | 0.9722 | max_epochs | 100 | 0.003 | 10.67 | 10.7 | 0.0003052 | True |  |  |
| common_comparison | masked_transformer__p+3.0dBm | learned | masked_transformer | 3 | 5 | complete | True | 0.8919 | max_epochs | 100 | 0.003 | 8.918 | 8.869 | 0.002751 | True |  |  |
| common_comparison | masked_transformer__p+6.0dBm | learned | masked_transformer | 6 | 5 | complete | True | 0.6998 | max_epochs | 100 | 0.003 | 5.8 | 5.792 | 0.02571 | True |  |  |
| common_comparison | nleformer__p+0.0dBm | learned | nleformer | 0 | 7 | complete | True | 0.01477 | early_stopping | 68 | 0.0003 | 10.65 | 10.65 | 0.0003268 | True |  |  |
| common_comparison | nleformer__p+3.0dBm | learned | nleformer | 3 | 7 | complete | True | 0.8196 | max_epochs | 100 | 0.003 | 8.373 | 8.333 | 0.004527 | True |  |  |
| common_comparison | nleformer__p+6.0dBm | learned | nleformer | 6 | 7 | complete | True | 0.6786 | max_epochs | 100 | 0.003 | 5.682 | 5.676 | 0.02728 | True |  |  |
| common_comparison | performer__p+0.0dBm | learned | performer | 0 | 8 | complete | True | 0.01467 | early_stopping | 40 | 0.001 | 10.63 | 10.66 | 0.0003214 | True |  |  |
| common_comparison | performer__p+3.0dBm | learned | performer | 3 | 8 | complete | True | 0.02391 | early_stopping | 36 | 0.0003 | 8.082 | 8.045 | 0.005787 | True |  |  |
| common_comparison | performer__p+6.0dBm | learned | performer | 6 | 8 | complete | True | 0.4541 | early_stopping | 95 | 0.003 | 4.46 | 4.464 | 0.04727 | True |  |  |
| common_comparison | preformer__p+0.0dBm | learned | preformer | 0 | 9 | complete | True | 0.974 | max_epochs | 100 | 0.003 | 10.63 | 10.67 | 0.0003165 | True |  |  |
| common_comparison | preformer__p+3.0dBm | learned | preformer | 3 | 9 | complete | True | 0.8611 | max_epochs | 100 | 0.003 | 8.701 | 8.641 | 0.003422 | True |  |  |
| common_comparison | preformer__p+6.0dBm | learned | preformer | 6 | 9 | complete | True | 0.4766 | max_epochs | 100 | 0.003 | 4.499 | 4.48 | 0.04697 | True |  |  |
| common_comparison | ltne_sc_derived__p+0.0dBm | learned | ltne | 0 | 6 | complete | True | 0.9746 | early_stopping | 56 | 0.003 | 10.66 | 10.73 | 0.0002924 | True |  |  |
| common_comparison | ltne_sc_derived__p+3.0dBm | learned | ltne | 3 | 6 | complete | True | 0.8593 | early_stopping | 91 | 0.003 | 8.62 | 8.596 | 0.00357 | True |  |  |
| common_comparison | ltne_sc_derived__p+6.0dBm | learned | ltne | 6 | 6 | complete | True | 0.4467 | max_epochs | 100 | 0.003 | 4.256 | 4.271 | 0.05101 | True |  |  |
| common_extended | transformer__p+3.0dBm | learned | transformer | 3 | 4 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/transformer__p+3.0dBm |
| common_extended | nleformer__p+6.0dBm | learned | nleformer | 6 | 7 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/nleformer__p+6.0dBm |
| common_extended | transformer__p+6.0dBm | learned | transformer | 6 | 4 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/transformer__p+6.0dBm |
| common_extended | masked_transformer__p+6.0dBm | learned | masked_transformer | 6 | 5 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/masked_transformer__p+6.0dBm |
| common_extended | masked_transformer__p+0.0dBm | learned | masked_transformer | 0 | 5 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/masked_transformer__p+0.0dBm |
| common_extended | transformer__p+0.0dBm | learned | transformer | 0 | 4 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/transformer__p+0.0dBm |
| common_extended | nleformer__p+3.0dBm | learned | nleformer | 3 | 7 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/nleformer__p+3.0dBm |
| common_extended | triplet_nn__p+0.0dBm | learned | triplet_nn | 0 | 1 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/triplet_nn__p+0.0dBm |
| common_extended | masked_transformer__p+3.0dBm | learned | masked_transformer | 3 | 5 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/masked_transformer__p+3.0dBm |
| common_extended | cnn__p+6.0dBm | learned | cnn | 6 | 3 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/cnn__p+6.0dBm |
| common_extended | preformer__p+6.0dBm | learned | preformer | 6 | 9 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/preformer__p+6.0dBm |
| common_extended | cnn__p+3.0dBm | learned | cnn | 3 | 3 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/cnn__p+3.0dBm |
| common_extended | preformer__p+0.0dBm | learned | preformer | 0 | 9 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/preformer__p+0.0dBm |
| common_extended | preformer__p+3.0dBm | learned | preformer | 3 | 9 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/preformer__p+3.0dBm |
| common_extended | cnn__p+0.0dBm | learned | cnn | 0 | 3 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/cnn__p+0.0dBm |
| common_extended | ltne_sc_derived__p+6.0dBm | learned | ltne | 6 | 6 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/ltne_sc_derived__p+6.0dBm |
| common_extended | bilstm__p+3.0dBm | learned | bilstm | 3 | 2 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/bilstm__p+3.0dBm |
| common_extended | bilstm__p+6.0dBm | learned | bilstm | 6 | 2 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/bilstm__p+6.0dBm |
| common_extended | bilstm__p+0.0dBm | learned | bilstm | 0 | 2 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/bilstm__p+0.0dBm |
| common_extended | cnn_bilstm__p+3.0dBm | learned | cnn_bilstm | 3 | 3 | not_run |  |  |  |  |  |  |  |  |  |  | common_comparison/cnn_bilstm__p+3.0dBm |
| paper_reproduction | p1_dsp_only__p-1.0dBm | dsp_only |  | -1 | 1 | complete |  |  |  |  |  | 7.981 | 7.949 | 0.006258 |  |  |  |
| paper_reproduction | p1_dsp_only__p+0.0dBm | dsp_only |  | 0 | 1 | complete |  |  |  |  |  | 7.947 | 7.953 | 0.006237 |  |  |  |
| paper_reproduction | p1_dsp_only__p+1.0dBm | dsp_only |  | 1 | 1 | complete |  |  |  |  |  | 7.404 | 7.52 | 0.008729 |  |  |  |
| paper_reproduction | p1_dsp_only__p+2.0dBm | dsp_only |  | 2 | 1 | complete |  |  |  |  |  | 6.649 | 6.622 | 0.01604 |  |  |  |
| paper_reproduction | p1_dsp_only__p+3.0dBm | dsp_only |  | 3 | 1 | complete |  |  |  |  |  | 5.389 | 5.411 | 0.03113 |  |  |  |
| paper_reproduction | p1_dsp_only__p+4.0dBm | dsp_only |  | 4 | 1 | complete |  |  |  |  |  | 4.025 | 4.007 | 0.05634 |  |  |  |
| paper_reproduction | p1_dsp_only__p+5.0dBm | dsp_only |  | 5 | 1 | complete |  |  |  |  |  | 2.394 | 2.512 | 0.09089 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p-1.0dBm | dbp |  | -1 | 1 | complete |  |  |  |  |  | 8.925 | 8.931 | 0.002587 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+0.0dBm | dbp |  | 0 | 1 | complete |  |  |  |  |  | 9.697 | 9.669 | 0.001168 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+1.0dBm | dbp |  | 1 | 1 | complete |  |  |  |  |  | 10.23 | 10.25 | 0.0005685 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+2.0dBm | dbp |  | 2 | 1 | complete |  |  |  |  |  | 10.53 | 10.47 | 0.0004208 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+3.0dBm | dbp |  | 3 | 1 | complete |  |  |  |  |  | 10.38 | 10.42 | 0.0004523 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+4.0dBm | dbp |  | 4 | 1 | complete |  |  |  |  |  | 9.703 | 9.75 | 0.001061 |  |  |  |
| paper_reproduction | p1_dbp_1step_filtered__p+5.0dBm | dbp |  | 5 | 1 | complete |  |  |  |  |  | 8.51 | 8.508 | 0.003869 |  |  |  |
| paper_reproduction | p1_triplet_nn_zhang__p+3.0dBm | learned | triplet_nn_zhang | 3 | 1 | complete | True | 0.4981 | early_stopping | 63 | 0.003 | 7.746 | 7.766 | 0.00724 | True |  |  |
| paper_reproduction | p1_mlp_same_window__p+3.0dBm | learned | mlp | 3 | 1,2 | complete | True | 0.1083 | early_stopping | 24 | 0.003 | 5.181 | 5.202 | 0.03438 | True |  |  |
| paper_reproduction | p2_dsp_only__p-1.0dBm | dsp_only |  | -1 | 2 | complete |  |  |  |  |  | 9.745 | 9.796 | 0.001005 |  |  |  |
| paper_reproduction | p2_dsp_only__p+0.0dBm | dsp_only |  | 0 | 2 | complete |  |  |  |  |  | 10.15 | 10.12 | 0.0006694 |  |  |  |
| paper_reproduction | p2_dsp_only__p+1.0dBm | dsp_only |  | 1 | 2 | complete |  |  |  |  |  | 10.04 | 10.04 | 0.0007477 |  |  |  |
| paper_reproduction | p2_dsp_only__p+2.0dBm | dsp_only |  | 2 | 2 | complete |  |  |  |  |  | 9.545 | 9.529 | 0.00137 |  |  |  |
| paper_reproduction | p2_dsp_only__p+3.0dBm | dsp_only |  | 3 | 2 | complete |  |  |  |  |  | 8.62 | 8.589 | 0.003591 |  |  |  |
| paper_reproduction | p2_dsp_only__p+4.0dBm | dsp_only |  | 4 | 2 | complete |  |  |  |  |  | 7.442 | 7.383 | 0.009651 |  |  |  |
| paper_reproduction | p2_dsp_only__p+5.0dBm | dsp_only |  | 5 | 2 | complete |  |  |  |  |  | 5.971 | 6.042 | 0.02249 |  |  |  |
| paper_reproduction | p2_dsp_only__p+6.0dBm | dsp_only |  | 6 | 2 | complete |  |  |  |  |  | 4.472 | 4.447 | 0.0476 |  |  |  |
| paper_reproduction | p2_mlp_freire__p+4.0dBm | learned | mlp_freire | 4 | 2 | complete | True | 0.6192 | max_epochs | 100 | 0.001 | 7.981 | 7.922 | 0.006397 | True |  |  |
| paper_reproduction | p2_bilstm_freire__p+4.0dBm | learned | bilstm_freire | 4 | 2 | complete | True | 0.8583 | time_limit | 80 | 0.003 | 8.876 | 8.833 | 0.002848 | True |  |  |
| paper_reproduction | p3_dsp_only__p+3.0dBm | dsp_only |  | 3 | 3 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p3_dsp_only__p+5.0dBm | dsp_only |  | 5 | 3 | complete |  |  |  |  |  | 11.19 | 11.41 | 9.894e-05 |  |  |  |
| paper_reproduction | p3_dsp_only__p+7.0dBm | dsp_only |  | 7 | 3 | complete |  |  |  |  |  | 8.958 | 8.975 | 0.002474 |  |  |  |
| paper_reproduction | p3_dsp_only__p+9.0dBm | dsp_only |  | 9 | 3 | complete |  |  |  |  |  | 6.041 | 6.06 | 0.02226 |  |  |  |
| paper_reproduction | p3_dsp_only__p+11.0dBm | dsp_only |  | 11 | 3 | complete |  |  |  |  |  | 2.662 | 2.631 | 0.08791 |  |  |  |
| paper_reproduction | p3_cnn_bilstm_freire__p+9.0dBm | learned | cnn_bilstm_freire | 9 | 3 | complete | True | 0.9325 | time_limit | 67 | 0.003 | 13.12 | 13.39 | 1.477e-06 | True |  |  |
| paper_reproduction | p3_cnn_freire__p+9.0dBm | learned | cnn_freire | 9 | 3 | complete | True | 0.7023 | max_epochs | 100 | 0.003 | 9.435 | 9.455 | 0.001489 | True |  |  |
| paper_reproduction | p4_dsp_only__p-4.0dBm | dsp_only |  | -4 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dsp_only__p-3.0dBm | dsp_only |  | -3 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dsp_only__p-2.0dBm | dsp_only |  | -2 | 4 | complete |  |  |  |  |  | 13.55 | 13.39 | 1.477e-06 |  |  |  |
| paper_reproduction | p4_dsp_only__p-1.0dBm | dsp_only |  | -1 | 4 | complete |  |  |  |  |  | 12.17 | 12.33 | 1.772e-05 |  |  |  |
| paper_reproduction | p4_dsp_only__p+0.0dBm | dsp_only |  | 0 | 4 | complete |  |  |  |  |  | 11.39 | 11.33 | 0.0001137 |  |  |  |
| paper_reproduction | p4_dsp_only__p+1.0dBm | dsp_only |  | 1 | 4 | complete |  |  |  |  |  | 10.3 | 10.26 | 0.0005631 |  |  |  |
| paper_reproduction | p4_dsp_only__p+2.0dBm | dsp_only |  | 2 | 4 | complete |  |  |  |  |  | 9.288 | 9.164 | 0.002038 |  |  |  |
| paper_reproduction | p4_dsp_only__p+3.0dBm | dsp_only |  | 3 | 4 | complete |  |  |  |  |  | 8.108 | 8.113 | 0.005466 |  |  |  |
| paper_reproduction | p4_linear__p-4.0dBm | linear |  | -4 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_linear__p-3.0dBm | linear |  | -3 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_linear__p-2.0dBm | linear |  | -2 | 4 | complete |  |  |  |  |  | 13.55 | 13.39 | 1.477e-06 |  |  |  |
| paper_reproduction | p4_linear__p-1.0dBm | linear |  | -1 | 4 | complete |  |  |  |  |  | 12.15 | 12.32 | 1.821e-05 |  |  |  |
| paper_reproduction | p4_linear__p+0.0dBm | linear |  | 0 | 4 | complete |  |  |  |  |  | 11.37 | 11.33 | 0.0001142 |  |  |  |
| paper_reproduction | p4_linear__p+1.0dBm | linear |  | 1 | 4 | complete |  |  |  |  |  | 10.3 | 10.25 | 0.0005641 |  |  |  |
| paper_reproduction | p4_linear__p+2.0dBm | linear |  | 2 | 4 | complete |  |  |  |  |  | 9.277 | 9.17 | 0.002025 |  |  |  |
| paper_reproduction | p4_linear__p+3.0dBm | linear |  | 3 | 4 | complete |  |  |  |  |  | 8.111 | 8.121 | 0.005431 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p-4.0dBm | dbp |  | -4 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p-3.0dBm | dbp |  | -3 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p-2.0dBm | dbp |  | -2 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p-1.0dBm | dbp |  | -1 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p+0.0dBm | dbp |  | 0 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p+1.0dBm | dbp |  | 1 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p+2.0dBm | dbp |  | 2 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_dbp_10stps__p+3.0dBm | dbp |  | 3 | 4 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p4_transformer_gautam__p+3.0dBm | learned | transformer_gautam | 3 | 4 | complete | True | 0.702 | max_epochs | 100 | 0.003 | 8.432 | 8.443 | 0.004105 | True |  |  |
| paper_reproduction | p5_dsp_only__p-2.0dBm | dsp_only |  | -2 | 5 | complete |  |  |  |  |  | 6.806 | 6.788 | 0.01445 |  |  |  |
| paper_reproduction | p5_dsp_only__p-1.0dBm | dsp_only |  | -1 | 5 | complete |  |  |  |  |  | 7.27 | 7.264 | 0.0105 |  |  |  |
| paper_reproduction | p5_dsp_only__p+0.0dBm | dsp_only |  | 0 | 5 | complete |  |  |  |  |  | 7.401 | 7.411 | 0.009456 |  |  |  |
| paper_reproduction | p5_dsp_only__p+1.0dBm | dsp_only |  | 1 | 5 | complete |  |  |  |  |  | 7.023 | 7.124 | 0.01158 |  |  |  |
| paper_reproduction | p5_dsp_only__p+2.0dBm | dsp_only |  | 2 | 5 | complete |  |  |  |  |  | 6.404 | 6.382 | 0.01854 |  |  |  |
| paper_reproduction | p5_dsp_only__p+3.0dBm | dsp_only |  | 3 | 5 | complete |  |  |  |  |  | 5.267 | 5.285 | 0.03307 |  |  |  |
| paper_reproduction | p5_dsp_only__p+4.0dBm | dsp_only |  | 4 | 5 | complete |  |  |  |  |  | 3.963 | 3.95 | 0.05755 |  |  |  |
| paper_reproduction | p5_masked_transformer_t6__p+2.0dBm | learned | masked_transformer_hamgini_t6 | 2 | 5 | complete | True | 0.05415 | early_stopping | 21 | 0.003 | 6.397 | 6.365 | 0.01872 | True |  |  |
| paper_reproduction | p5_transformer_t6_nomask__p+2.0dBm | learned | masked_transformer_hamgini_t6_nomask | 2 | 5 | complete | True | 0.8086 | max_epochs | 100 | 0.003 | 7.743 | 7.72 | 0.007502 | True |  |  |
| paper_reproduction | p6c_dsp_only__p-3.0dBm | dsp_only |  | -3 | 6 | complete |  |  |  |  |  | 10.17 | 10.18 | 0.0006254 |  |  |  |
| paper_reproduction | p6c_dsp_only__p-2.0dBm | dsp_only |  | -2 | 6 | complete |  |  |  |  |  | 10.62 | 10.63 | 0.0003379 |  |  |  |
| paper_reproduction | p6c_dsp_only__p-1.0dBm | dsp_only |  | -1 | 6 | complete |  |  |  |  |  | 10.69 | 10.71 | 0.0003017 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+0.0dBm | dsp_only |  | 0 | 6 | complete |  |  |  |  |  | 10.23 | 10.21 | 0.0005963 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+1.0dBm | dsp_only |  | 1 | 6 | complete |  |  |  |  |  | 9.341 | 9.343 | 0.001684 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+2.0dBm | dsp_only |  | 2 | 6 | complete |  |  |  |  |  | 8.202 | 8.178 | 0.005177 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+3.0dBm | dsp_only |  | 3 | 6 | complete |  |  |  |  |  | 6.776 | 6.742 | 0.01489 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+4.0dBm | dsp_only |  | 4 | 6 | complete |  |  |  |  |  | 5.249 | 5.24 | 0.03377 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+5.0dBm | dsp_only |  | 5 | 6 | complete |  |  |  |  |  | 3.566 | 3.633 | 0.06433 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+6.0dBm | dsp_only |  | 6 | 6 | complete |  |  |  |  |  | 1.848 | 1.912 | 0.1063 |  |  |  |
| paper_reproduction | p6c_dsp_only__p+7.0dBm | dsp_only |  | 7 | 6 | complete |  |  |  |  |  | 0.04189 | 0.0321 | 0.1578 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p-3.0dBm | dbp |  | -3 | 6 | complete |  |  |  |  |  | 10.73 | 10.77 | 0.000276 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p-2.0dBm | dbp |  | -2 | 6 | complete |  |  |  |  |  | 11.69 | 11.71 | 5.854e-05 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p-1.0dBm | dbp |  | -1 | 6 | complete |  |  |  |  |  | 12.62 | 12.69 | 8.091e-06 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+0.0dBm | dbp |  | 0 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+1.0dBm | dbp |  | 1 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+2.0dBm | dbp |  | 2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+3.0dBm | dbp |  | 3 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+4.0dBm | dbp |  | 4 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+5.0dBm | dbp |  | 5 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+6.0dBm | dbp |  | 6 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_ideal__p+7.0dBm | dbp |  | 7 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p-3.0dBm | dbp |  | -3 | 6 | complete |  |  |  |  |  | 10.7 | 10.73 | 0.0002898 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p-2.0dBm | dbp |  | -2 | 6 | complete |  |  |  |  |  | 11.67 | 11.63 | 6.853e-05 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p-1.0dBm | dbp |  | -1 | 6 | complete |  |  |  |  |  | 12.5 | 12.67 | 8.567e-06 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+0.0dBm | dbp |  | 0 | 6 | complete |  |  |  |  |  | 13.3 | 13.3 | 1.904e-06 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+1.0dBm | dbp |  | 1 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+2.0dBm | dbp |  | 2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+3.0dBm | dbp |  | 3 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+4.0dBm | dbp |  | 4 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+5.0dBm | dbp |  | 5 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+6.0dBm | dbp |  | 6 | 6 | complete |  |  |  |  |  | 12.92 | 12.81 | 6.187e-06 |  |  |  |
| paper_reproduction | p6c_dbp_1step_filtered__p+7.0dBm | dbp |  | 7 | 6 | complete |  |  |  |  |  | 11.67 | 11.63 | 6.853e-05 |  |  |  |
| paper_reproduction | p6c_ltne__p+0.0dBm | learned | ltne_fang | 0 | 6 | complete | True | 0.9581 | time_limit | 94 | 0.003 | 10.21 | 10.21 | 0.0006002 | True |  |  |
| paper_reproduction | p6c_ltne__p+3.0dBm | learned | ltne_fang | 3 | 6 | complete | True | 0.6119 | time_limit | 96 | 0.003 | 6.808 | 6.779 | 0.01454 | True |  |  |
| paper_reproduction | p6c_ltne__p+6.0dBm | learned | ltne_fang | 6 | 6 | complete | True | 0.2699 | time_limit | 96 | 0.003 | 1.85 | 1.918 | 0.1062 | True |  |  |
| paper_reproduction | p6c_transformer_ofdm__p+0.0dBm | learned | transformer_ofdm | 0 | 6 | complete | False | -0.136 | early_stopping | 71 | 0.003 | 9.19 | 9.179 | 0.002006 | True |  |  |
| paper_reproduction | p6c_transformer_ofdm__p+3.0dBm | learned | transformer_ofdm | 3 | 6 | complete | True | 0.1705 | max_epochs | 100 | 0.003 | 6.463 | 6.43 | 0.01802 | True |  |  |
| paper_reproduction | p6c_transformer_ofdm__p+6.0dBm | learned | transformer_ofdm | 6 | 6 | complete | True | 0.1704 | early_stopping | 71 | 0.003 | 1.286 | 1.343 | 0.1216 | True |  |  |
| paper_reproduction | p6c_performer_ofdm__p+0.0dBm | learned | performer | 0 | 6,8 | complete | False | -1.604 | max_epochs | 100 | 0.003 | 6.483 | 6.481 | 0.01748 | True |  |  |
| paper_reproduction | p6c_performer_ofdm__p+3.0dBm | learned | performer | 3 | 6,8 | complete | False | -0.582 | max_epochs | 100 | 0.003 | 4.92 | 4.9 | 0.03937 | True |  |  |
| paper_reproduction | p6c_performer_ofdm__p+6.0dBm | learned | performer | 6 | 6,8 | complete | False | -0.05114 | max_epochs | 100 | 0.003 | 0.897 | 0.952 | 0.1322 | True |  |  |
| paper_reproduction | p6c_cnn__p+0.0dBm | learned | cnn | 0 | 6,3 | complete | True | 0.2847 | max_epochs | 100 | 0.003 | 9.994 | 9.986 | 0.0007967 | True |  |  |
| paper_reproduction | p6c_cnn__p+3.0dBm | learned | cnn | 3 | 6,3 | complete | True | 0.3628 | max_epochs | 100 | 0.003 | 6.694 | 6.648 | 0.01578 | True |  |  |
| paper_reproduction | p6c_cnn__p+6.0dBm | learned | cnn | 6 | 6,3 | complete | True | 0.2101 | early_stopping | 30 | 0.003 | 1.611 | 1.667 | 0.1128 | True |  |  |
| paper_reproduction | p6c_bilstm__p+0.0dBm | learned | bilstm | 0 | 6,2 | complete | True | 0.4612 | early_stopping | 58 | 0.003 | 10.11 | 10.12 | 0.000673 | True |  |  |
| paper_reproduction | p6c_bilstm__p+3.0dBm | learned | bilstm | 3 | 6,2 | complete | True | 0.3614 | time_limit | 75 | 0.001 | 7.061 | 7.022 | 0.01241 | True |  |  |
| paper_reproduction | p6c_bilstm__p+6.0dBm | learned | bilstm | 6 | 6,2 | complete | True | 0.2866 | early_stopping | 48 | 0.003 | 1.9 | 1.953 | 0.1053 | True |  |  |
| paper_reproduction | p6_dsp_only__p-6.0dBm | dsp_only |  | -6 | 6 | complete |  |  |  |  |  | 11.59 | 11.6 | 7.187e-05 |  |  |  |
| paper_reproduction | p6_dsp_only__p-4.0dBm | dsp_only |  | -4 | 6 | complete |  |  |  |  |  | 12.78 | 13.56 | 9.519e-07 |  |  |  |
| paper_reproduction | p6_dsp_only__p-2.0dBm | dsp_only |  | -2 | 6 | complete |  |  |  |  |  | 13.14 | 13.81 | 4.759e-07 |  |  |  |
| paper_reproduction | p6_dsp_only__p+0.0dBm | dsp_only |  | 0 | 6 | complete |  |  |  |  |  | 13.14 | 13.3 | 1.904e-06 |  |  |  |
| paper_reproduction | p6_dsp_only__p+2.0dBm | dsp_only |  | 2 | 6 | complete |  |  |  |  |  | 10.88 | 10.92 | 0.0002204 |  |  |  |
| paper_reproduction | p6_dbp_ideal__p-6.0dBm | dbp |  | -6 | 6 | complete |  |  |  |  |  | 11.69 | 11.65 | 6.52e-05 |  |  |  |
| paper_reproduction | p6_dbp_ideal__p-4.0dBm | dbp |  | -4 | 6 | complete |  |  |  |  |  | 13.02 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_ideal__p-2.0dBm | dbp |  | -2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_ideal__p+0.0dBm | dbp |  | 0 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_ideal__p+2.0dBm | dbp |  | 2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_1step_filtered__p-6.0dBm | dbp |  | -6 | 6 | complete |  |  |  |  |  | 11.67 | 11.65 | 6.52e-05 |  |  |  |
| paper_reproduction | p6_dbp_1step_filtered__p-4.0dBm | dbp |  | -4 | 6 | complete |  |  |  |  |  | 13.02 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_1step_filtered__p-2.0dBm | dbp |  | -2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_1step_filtered__p+0.0dBm | dbp |  | 0 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_dbp_1step_filtered__p+2.0dBm | dbp |  | 2 | 6 | complete |  |  |  |  |  | 13.14 | 13.41 | 0 |  |  |  |
| paper_reproduction | p6_ltne_fang__p-2.0dBm | learned | ltne_fang | -2 | 6 | complete | True | 0.9991 | time_limit | 95 | 0.003 | 13.14 | 13.41 | 0 | True |  |  |
| paper_reproduction | p6_ltne_fang__p+2.0dBm | learned | ltne_fang | 2 | 6 | complete | True | 0.9776 | early_stopping | 76 | 0.003 | 10.82 | 10.88 | 0.0002323 | True |  |  |
| paper_reproduction | p6_ltne_fang_paper_training__p-2.0dBm | learned | ltne_fang | -2 | 6 | complete | True | 0.9989 | time_limit | 43 | 0.0001 | 13.14 | 13.41 | 0 | True |  |  |
| paper_reproduction | p6_ltne_fang_paper_training__p+2.0dBm | learned | ltne_fang | 2 | 6 | complete | True | 0.9769 | early_stopping | 39 | 0.0001 | 10.85 | 10.86 | 0.0002403 | True |  |  |
| paper_reproduction | p6_transformer_ofdm__p-2.0dBm | learned | transformer_ofdm | -2 | 6 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_transformer_ofdm__p+2.0dBm | learned | transformer_ofdm | 2 | 6 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_performer_ofdm__p-2.0dBm | learned | performer | -2 | 6,8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_performer_ofdm__p+2.0dBm | learned | performer | 2 | 6,8 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_cnn__p-2.0dBm | learned | cnn | -2 | 6,3 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_cnn__p+2.0dBm | learned | cnn | 2 | 6,3 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_bilstm__p-2.0dBm | learned | bilstm | -2 | 6,2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p6_bilstm__p+2.0dBm | learned | bilstm | 2 | 6,2 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_dsp_only__p+1.0dBm | dsp_only |  | 1 | 7 | complete |  |  |  |  |  | 11.04 | 11.08 | 0.0001718 |  |  |  |
| paper_reproduction | p7_dsp_only__p+3.0dBm | dsp_only |  | 3 | 7 | complete |  |  |  |  |  | 12.76 | 12.63 | 9.352e-06 |  |  |  |
| paper_reproduction | p7_dsp_only__p+5.0dBm | dsp_only |  | 5 | 7 | complete |  |  |  |  |  | 13.55 | 13.55 | 9.844e-07 |  |  |  |
| paper_reproduction | p7_dsp_only__p+7.0dBm | dsp_only |  | 7 | 7 | complete |  |  |  |  |  | 12.48 | 12.48 | 1.28e-05 |  |  |  |
| paper_reproduction | p7_dsp_only__p+9.0dBm | dsp_only |  | 9 | 7 | complete |  |  |  |  |  | 10.09 | 10.08 | 0.0007083 |  |  |  |
| paper_reproduction | p7_dsp_only__p+10.0dBm | dsp_only |  | 10 | 7 | complete |  |  |  |  |  | 8.512 | 8.571 | 0.003653 |  |  |  |
| paper_reproduction | p7_dsp_only__p+11.0dBm | dsp_only |  | 11 | 7 | complete |  |  |  |  |  | 6.889 | 6.917 | 0.0133 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+1.0dBm | dbp |  | 1 | 7 | complete |  |  |  |  |  | 11.09 | 11.14 | 0.000156 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+3.0dBm | dbp |  | 3 | 7 | complete |  |  |  |  |  | 13.12 | 12.83 | 5.907e-06 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+5.0dBm | dbp |  | 5 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+7.0dBm | dbp |  | 7 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+9.0dBm | dbp |  | 9 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+10.0dBm | dbp |  | 10 | 7 | complete |  |  |  |  |  | 13.28 | 13.55 | 9.844e-07 |  |  |  |
| paper_reproduction | p7_dbp_8stps__p+11.0dBm | dbp |  | 11 | 7 | complete |  |  |  |  |  | 12.19 | 12.36 | 1.674e-05 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+1.0dBm | dbp |  | 1 | 7 | complete |  |  |  |  |  | 11.11 | 11.14 | 0.000155 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+3.0dBm | dbp |  | 3 | 7 | complete |  |  |  |  |  | 13.12 | 12.87 | 5.414e-06 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+5.0dBm | dbp |  | 5 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+7.0dBm | dbp |  | 7 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+9.0dBm | dbp |  | 9 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+10.0dBm | dbp |  | 10 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_dbp_32stps__p+11.0dBm | dbp |  | 11 | 7 | complete |  |  |  |  |  | 13.12 | 13.39 | 0 |  |  |  |
| paper_reproduction | p7_nleformer_shi__p+7.0dBm | learned | nleformer_shi | 7 | 7 | complete | True | 0.9857 | early_stopping | 57 | 0.003 | 12.15 | 12.22 | 2.215e-05 | True |  |  |
| paper_reproduction | p7_nleformer_shi__p+10.0dBm | learned | nleformer_shi | 10 | 7 | complete | True | 0.8736 | time_limit | 77 | 0.003 | 8.874 | 8.916 | 0.002626 | True |  |  |
| paper_reproduction | p7_nleformer_shi_gmi__p+7.0dBm | learned | nleformer_shi | 7 | 7 | complete | False | -48.5 | early_stopping | 17 | 0.001 | -4.676 | -4.654 | 0.2792 | True |  |  |
| paper_reproduction | p7_nleformer_shi_gmi__p+10.0dBm | learned | nleformer_shi | 10 | 7 | complete | False | -15.73 | early_stopping | 19 | 0.0003 | -4.659 | -4.687 | 0.28 | True |  |  |
| paper_reproduction | p7_transformer_shi__p+7.0dBm | learned | nleformer_shi_transformer | 7 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_transformer_shi__p+10.0dBm | learned | nleformer_shi_transformer | 10 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_bilstm_shi__p+7.0dBm | learned | bilstm_shi | 7 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_bilstm_shi__p+10.0dBm | learned | bilstm_shi | 10 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_gru_shi__p+7.0dBm | learned | gru_shi | 7 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
| paper_reproduction | p7_gru_shi__p+10.0dBm | learned | gru_shi | 10 | 7 | not_run |  |  |  |  |  |  |  |  |  |  |  |
