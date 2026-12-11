Steps:



1\. BUILD DATASET

* demographic info
* type of initial icu admission
* intial vital signs and laboratory test results within 24 h of ICU admission
* SOFA and Glasgow Coma Scale scores within 24 h of ICY admission
* comorbidities (hypertension, diabetes, acute myocardial infarction, chronic obstructive pulmonary diseases, stroke, chronic kidney disease, acute kidney injury)
* use of mechanical ventilation, continuous renal replacement therapy (CRRT)
* use of vasopressors, and sedatives within 24 h of ICU admissions
* obviously conflicting values considered missing <- how will I know if they are obviously conflicting?
* remove variables with more than 20% missing values
* other missing values imputed using MICE
* multicategorical variables encoded via one-hot encoding





2\. IDENTIFY COHORTS

* exclude patients < 18 years old
* exclude patients with repeated ICU admission
* exclude patients with ICU stay <24 h
* exclude any patients not assessed or unable to assess for sepsis
* exclude any patients where delirium precedes sepsis or delirium occurs outside the ICU
* divide data into training:internal validation in a 7:3 ratio



3\. STATISTICAL ANALYSIS

* least absolute shrinkage and selection operator (LASSO) regression for dimensionality reduction/ feature selection
* build the following predictive models:

  * logistic regression
  * support vector machine
  * decision tree
  * random forest
  * extreme gradient boosting
  * k-nearest neighbors
  * naive bayes



4\. EVALUATION

* AUROC
* specificity
* sensitivity
* positive predictive value
* negative predictive value
* accuracy
* kappa coefficient
* calibration curves
* decision curve analysis
* SHAP on the final predictive model
* partial dependence curves



* 

