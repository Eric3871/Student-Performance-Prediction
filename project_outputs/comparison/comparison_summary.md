### Final findings
**Regression:** Linear Regression had the lowest test RMSE (0.200), followed by Random Forest (0.225) and Decision Tree (0.302). Its MAE was 0.160 GPA points and R² was 0.953. Compared with the mean baseline (RMSE 0.925), it reduced RMSE by 78.4%.

**Generalization:** Linear Regression had training R² of 0.954 and testing R² of 0.953. Its mean CV RMSE was 0.197. The train/test gap and CV spread help us understand model consistency. The test results are our main comparison.

**Feature dependence:** Absences had the highest Random Forest importance (82.5%). Removing Absences changed Linear Regression's test RMSE from 0.200 to 0.900 and R² from 0.953 to 0.055. This shows the models' reliance on attendance, not that attendance alone causes lower grades.

**Classification:** Logistic Regression achieved the highest AUC (0.991), with precision 0.967 and recall 0.929. This is separate from numerical GPA prediction.

**Ethics:** Adding Gender and Ethnicity changed RMSE from 0.199650 to 0.199952 (difference +0.000302 GPA points) and R² from 0.953434 to 0.953293. We should consider these differences alongside privacy and fairness concerns.

**Model selection:** We recommend Linear Regression for this classroom project because it has the lowest test error and is easier to explain than a tree ensemble. Added model complexity did not improve test performance. We keep Gender and Ethnicity out of the main predictive model and reserve them for fairness evaluation. These findings are limited to our synthetic dataset.