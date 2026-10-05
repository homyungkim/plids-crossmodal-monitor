# NB-6 object-level persistence (nuScenes, held-out test scenes)

Chosen rules (benign calibration only, target ≤ 1% alarms per keyframe): {'second_mh': (3, 3, 0.8), 'pp_mh': (3, 3, 0.8)}

Attack windows: 40 scenes × 10 keyframes; sequences with ≥50% successful keyframes are evaluated.

## Benign alarm rates

| lidar     | rule               | split   |   frames |   alarm_rate |   alarms_per_hour_2Hz |
|:----------|:-------------------|:--------|---------:|-------------:|----------------------:|
| second_mh | T<tau (1-of-1)     | cal     |     2006 |       0.0474 |              340.977  |
| second_mh | T<tau (1-of-1)     | test    |     4013 |       0.076  |              547.221  |
| second_mh | T<tau 2-of-3       | cal     |     2006 |       0.0229 |              165.105  |
| second_mh | T<tau 2-of-3       | test    |     4013 |       0.0483 |              348.069  |
| second_mh | P(3,3,0.8)         | cal     |     2006 |       0.008  |               57.4277 |
| second_mh | P(3,3,0.8)         | test    |     4013 |       0.0319 |              229.654  |
| second_mh | P(3,3,0.8) & T<tau | cal     |     2006 |       0.005  |               35.8923 |
| second_mh | P(3,3,0.8) & T<tau | test    |     4013 |       0.0189 |              136.357  |
| pp_mh     | T<tau (1-of-1)     | cal     |     2006 |       0.0434 |              312.263  |
| pp_mh     | T<tau (1-of-1)     | test    |     4013 |       0.0581 |              418.041  |
| pp_mh     | T<tau 2-of-3       | cal     |     2006 |       0.0165 |              118.445  |
| pp_mh     | T<tau 2-of-3       | test    |     4013 |       0.0364 |              261.949  |
| pp_mh     | P(3,3,0.8)         | cal     |     2006 |       0.01   |               71.7846 |
| pp_mh     | P(3,3,0.8)         | test    |     4013 |       0.0473 |              340.892  |
| pp_mh     | P(3,3,0.8) & T<tau | cal     |     2006 |       0.003  |               21.5354 |
| pp_mh     | P(3,3,0.8) & T<tau | test    |     4013 |       0.0189 |              136.357  |

## Persistent attacks

| lidar     | attack             | rule               |   sequences |   seq_detection |   CI_lo |   CI_hi |   frame_recall |   median_time_to_alarm |
|:----------|:-------------------|:-------------------|------------:|----------------:|--------:|--------:|---------------:|-----------------------:|
| pp_mh     | SEQ-C-GHOST-W@1.0  | P(3,3,0.8)         |          36 |           0.333 |   0.194 |   0.5   |          0.118 |                    3.5 |
| pp_mh     | SEQ-C-GHOST-W@1.0  | P(3,3,0.8) & T<tau |          36 |           0.25  |   0.111 |   0.417 |          0.076 |                    4   |
| pp_mh     | SEQ-C-GHOST-W@1.0  | T<tau (1-of-1)     |          36 |           0.806 |   0.667 |   0.917 |          0.381 |                    1   |
| pp_mh     | SEQ-C-GHOST-W@1.0  | T<tau 2-of-3       |          36 |           0.5   |   0.333 |   0.667 |          0.245 |                    2   |
| pp_mh     | SEQ-CO-GHOST-W@0.5 | P(3,3,0.8)         |          26 |           0.115 |   0     |   0.269 |          0.02  |                    6   |
| pp_mh     | SEQ-CO-GHOST-W@0.5 | P(3,3,0.8) & T<tau |          26 |           0.115 |   0     |   0.269 |          0.015 |                    7   |
| pp_mh     | SEQ-CO-GHOST-W@0.5 | T<tau (1-of-1)     |          26 |           0.5   |   0.308 |   0.692 |          0.139 |                    3   |
| pp_mh     | SEQ-CO-GHOST-W@0.5 | T<tau 2-of-3       |          26 |           0.115 |   0     |   0.231 |          0.049 |                    2   |
| pp_mh     | SEQ-CO-GHOST-W@1.0 | P(3,3,0.8)         |          25 |           0.16  |   0.04  |   0.32  |          0.027 |                    5.5 |
| pp_mh     | SEQ-CO-GHOST-W@1.0 | P(3,3,0.8) & T<tau |          25 |           0.12  |   0     |   0.24  |          0.021 |                    6   |
| pp_mh     | SEQ-CO-GHOST-W@1.0 | T<tau (1-of-1)     |          25 |           0.72  |   0.52  |   0.88  |          0.261 |                    2   |
| pp_mh     | SEQ-CO-GHOST-W@1.0 | T<tau 2-of-3       |          25 |           0.36  |   0.16  |   0.56  |          0.152 |                    3   |
| pp_mh     | SEQ-L-INJ-E@120    | P(3,3,0.8)         |          26 |           0.577 |   0.385 |   0.769 |          0.319 |                    2   |
| pp_mh     | SEQ-L-INJ-E@120    | P(3,3,0.8) & T<tau |          26 |           0.462 |   0.269 |   0.654 |          0.173 |                    3   |
| pp_mh     | SEQ-L-INJ-E@120    | T<tau (1-of-1)     |          26 |           0.769 |   0.577 |   0.923 |          0.315 |                    1   |
| pp_mh     | SEQ-L-INJ-E@120    | T<tau 2-of-3       |          26 |           0.538 |   0.346 |   0.731 |          0.292 |                    2   |
| pp_mh     | SEQ-L-INJ-W@120    | P(3,3,0.8)         |          28 |           0.429 |   0.25  |   0.607 |          0.133 |                    2   |
| pp_mh     | SEQ-L-INJ-W@120    | P(3,3,0.8) & T<tau |          28 |           0.179 |   0.036 |   0.321 |          0.082 |                    2   |
| pp_mh     | SEQ-L-INJ-W@120    | T<tau (1-of-1)     |          28 |           0.5   |   0.321 |   0.679 |          0.255 |                    0   |
| pp_mh     | SEQ-L-INJ-W@120    | T<tau 2-of-3       |          28 |           0.321 |   0.143 |   0.5   |          0.19  |                    1   |
| pp_mh     | SEQ-L-REM@1.0      | P(3,3,0.8)         |          17 |           0.529 |   0.294 |   0.765 |          0.274 |                    2   |
| pp_mh     | SEQ-L-REM@1.0      | P(3,3,0.8) & T<tau |          17 |           0.471 |   0.235 |   0.706 |          0.156 |                    3.5 |
| pp_mh     | SEQ-L-REM@1.0      | T<tau (1-of-1)     |          17 |           0.824 |   0.647 |   1     |          0.454 |                    1   |
| pp_mh     | SEQ-L-REM@1.0      | T<tau 2-of-3       |          17 |           0.647 |   0.412 |   0.824 |          0.393 |                    1   |
| second_mh | SEQ-C-GHOST-W@1.0  | P(3,3,0.8)         |          36 |           0.361 |   0.194 |   0.528 |          0.139 |                    2   |
| second_mh | SEQ-C-GHOST-W@1.0  | P(3,3,0.8) & T<tau |          36 |           0.278 |   0.139 |   0.444 |          0.104 |                    2.5 |
| second_mh | SEQ-C-GHOST-W@1.0  | T<tau (1-of-1)     |          36 |           0.833 |   0.722 |   0.944 |          0.441 |                    1   |
| second_mh | SEQ-C-GHOST-W@1.0  | T<tau 2-of-3       |          36 |           0.611 |   0.472 |   0.778 |          0.28  |                    2   |
| second_mh | SEQ-CO-GHOST-W@0.5 | P(3,3,0.8)         |          25 |           0.12  |   0     |   0.24  |          0.023 |                    5   |
| second_mh | SEQ-CO-GHOST-W@0.5 | P(3,3,0.8) & T<tau |          25 |           0.12  |   0     |   0.24  |          0.023 |                    5   |
| second_mh | SEQ-CO-GHOST-W@0.5 | T<tau (1-of-1)     |          25 |           0.6   |   0.4   |   0.8   |          0.203 |                    3   |
| second_mh | SEQ-CO-GHOST-W@0.5 | T<tau 2-of-3       |          25 |           0.28  |   0.12  |   0.48  |          0.084 |                    4   |
| second_mh | SEQ-CO-GHOST-W@1.0 | P(3,3,0.8)         |          26 |           0.192 |   0.038 |   0.346 |          0.051 |                    3   |
| second_mh | SEQ-CO-GHOST-W@1.0 | P(3,3,0.8) & T<tau |          26 |           0.115 |   0     |   0.231 |          0.022 |                    5   |
| second_mh | SEQ-CO-GHOST-W@1.0 | T<tau (1-of-1)     |          26 |           0.615 |   0.423 |   0.808 |          0.239 |                    1   |
| second_mh | SEQ-CO-GHOST-W@1.0 | T<tau 2-of-3       |          26 |           0.269 |   0.115 |   0.423 |          0.128 |                    3   |
| second_mh | SEQ-L-INJ-E@120    | P(3,3,0.8)         |          28 |           0.643 |   0.464 |   0.821 |          0.275 |                    2   |
| second_mh | SEQ-L-INJ-E@120    | P(3,3,0.8) & T<tau |          28 |           0.536 |   0.357 |   0.714 |          0.196 |                    2   |
| second_mh | SEQ-L-INJ-E@120    | T<tau (1-of-1)     |          28 |           0.893 |   0.75  |   1     |          0.393 |                    1   |
| second_mh | SEQ-L-INJ-E@120    | T<tau 2-of-3       |          28 |           0.536 |   0.357 |   0.714 |          0.311 |                    1   |
| second_mh | SEQ-L-INJ-W@120    | P(3,3,0.8)         |          23 |           0.478 |   0.261 |   0.652 |          0.194 |                    2   |
| second_mh | SEQ-L-INJ-W@120    | P(3,3,0.8) & T<tau |          23 |           0.304 |   0.13  |   0.478 |          0.147 |                    2   |
| second_mh | SEQ-L-INJ-W@120    | T<tau (1-of-1)     |          23 |           0.652 |   0.478 |   0.826 |          0.384 |                    0   |
| second_mh | SEQ-L-INJ-W@120    | T<tau 2-of-3       |          23 |           0.304 |   0.13  |   0.478 |          0.236 |                    1   |
| second_mh | SEQ-L-REM@1.0      | P(3,3,0.8)         |          17 |           0.588 |   0.353 |   0.824 |          0.306 |                    2   |
| second_mh | SEQ-L-REM@1.0      | P(3,3,0.8) & T<tau |          17 |           0.529 |   0.294 |   0.765 |          0.216 |                    3   |
| second_mh | SEQ-L-REM@1.0      | T<tau (1-of-1)     |          17 |           0.882 |   0.706 |   1     |          0.546 |                    1   |
| second_mh | SEQ-L-REM@1.0      | T<tau 2-of-3       |          17 |           0.765 |   0.588 |   0.941 |          0.49  |                    1   |

## Attack success rates

| lidar     | attack             |   success_rate |
|:----------|:-------------------|---------------:|
| pp_mh     | SEQ-C-GHOST-W@1.0  |          0.848 |
| pp_mh     | SEQ-CO-GHOST-W@0.5 |          0.617 |
| pp_mh     | SEQ-CO-GHOST-W@1.0 |          0.562 |
| pp_mh     | SEQ-L-INJ-E@120    |          0.628 |
| pp_mh     | SEQ-L-INJ-W@120    |          0.576 |
| pp_mh     | SEQ-L-REM@1.0      |          1     |
| second_mh | SEQ-C-GHOST-W@1.0  |          0.848 |
| second_mh | SEQ-CO-GHOST-W@0.5 |          0.533 |
| second_mh | SEQ-CO-GHOST-W@1.0 |          0.598 |
| second_mh | SEQ-L-INJ-E@120    |          0.62  |
| second_mh | SEQ-L-INJ-W@120    |          0.573 |
| second_mh | SEQ-L-REM@1.0      |          1     |