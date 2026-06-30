# %% [markdown]
# IMPORTS
# ==================================================================================================================================================================================

# %%
# Install and Import neccessary packages
import pandas as pd
import anndata as ad
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import packages for neuron visualizations
from brainrender import Scene
from brainrender.actors import Points

import vedo
vedo.settings.default_backend= 'vtk'


#%pip install "scikit-learn==1.5.0"
from sklearn.model_selection import train_test_split #for splitting the data
from sklearn.linear_model import LogisticRegression #for my first classifier which is Logistic Regression

from sklearn.metrics import accuracy_score,precision_score, recall_score, classification_report, confusion_matrix, balanced_accuracy_score, ConfusionMatrixDisplay 
from sklearn.preprocessing import StandardScaler #so that we can scaling the coordinates
from sklearn.preprocessing import PolynomialFeatures
from IPython.display import display

#Get additonal imports needed for Random Forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import cross_val_score
from scipy.stats import randint

#%pip install imbalanced-learn
from imblearn.over_sampling import SMOTE #to adress the imbalance in the value counts within supertype

#Use PCA to reduce the dimensionality of the Gene variables so that we can facilitate clustering later.
from sklearn.decomposition import PCA

#Imports for Clustering
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from matplotlib import colormaps
from sklearn.datasets import make_blobs
import matplotlib.cm as cm
from sklearn import manifold
from matplotlib.patches import Patch

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from imblearn.pipeline import Pipeline  # to address data leakage identified in tuning

plt.rcParams.update({'font.size': 14})#change font size
from matplotlib.colors import LogNorm

from sklearn.model_selection import StratifiedKFold


# %% [markdown]
# 
# SECTION 1: LINKING GENE EXPRESSION (supertypes) TO CELL BODY POSITION (i.e. X, Y, Z LOCATIONS)[MERFISH DATASET]
# ==============================================================================================================================================

# %%
# load EC data (imputed MERFISH) object

source = r"C:\Users\niege\OneDrive\Desktop\Dissertation\Dissertation 1\ec_obj_imputed_log2 (1).h5ad"

ec_data = ad.read_h5ad(source)

print(ec_data)
# Create a pandas DataFrame from the AnnData object for easier manipulation
df = pd.DataFrame(ec_data.X, columns=ec_data.var_names)
df.info()
cell_metadata = ec_data.obs
cell_metadata.head(n = 5)

# %% [markdown]
# **********************************************************************************************************************************************************
# Classification Workflow:
# 1. Get the observations corresponding to the supertypes of interest
# 2. Split into training and test datasets (ensure you stratify using Y)
# 3. Build classifier using training dataset
# 4. Test classifier
# 5. Evaluate : 
# N.B We evaluate/assess classiers using the following metrix;
# 
# Accuracy: of all predictions, how many were correct?
# Precision score: When I predict class[i], how often (in terms of percentage) am I right?
# Recall score: What percentage of the true class[i] did I find?
# F1 support : between 0 and 1, with 1 as extremely and 0 as extremely bad. (it combines recall and precision)
# Support: number of true observation
# Confusion matrix, visualizes the correct and incorrect predictions and in what ways the algorithm confused classes
# **********************************************************************************************************************************************************
# 

# %%

#---------------------------- 1. Get the observations needed
#List the names of the supertypes (so i can subset them)
SupertypeNames = sorted(cell_metadata["supertype"].unique())
print(SupertypeNames)
#Supertypes of interest:'0010 L5/6 IT TPE-ENT Glut_4', '0007 L5/6 IT TPE-ENT Glut_1', '0008 L5/6 IT TPE-ENT Glut_2', '0129 NP PPP Glut_1'

#Get observations corresponding to the supertypes of interest
NewData = cell_metadata[cell_metadata["supertype"].isin([
    '0010 L5/6 IT TPE-ENT Glut_4', '0007 L5/6 IT TPE-ENT Glut_1', '0008 L5/6 IT TPE-ENT Glut_2', '0129 NP PPP Glut_1'])]
NewData["supertype"] = (NewData["supertype"].cat.remove_unused_categories() )#drops unused catergory names from the dataset
NewData.shape


# %%

# --------------------------- 2. Split into training and test datasets (ensure you stratify using Y)

SubsetData_Y = NewData['supertype']
SubsetData_X = NewData[['x_ccf', 'y_ccf', 'z_ccf']]

#Split data (use stratified to ensure the training is representative of the test in terms of proportions)
X_train, X_test, Y_train, Y_test = train_test_split(SubsetData_X, SubsetData_Y, test_size=0.25, random_state=6, 
                                                                    stratify=SubsetData_Y) 
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y: Train\n", Y_train.value_counts())
print("\n Y: Test\n", Y_test.value_counts())


# %%
#PREPROCESS
#scale predictors (needed for LR because its scale sensitive)
Scaler = StandardScaler()
Scaled_X_train= Scaler.fit_transform(X_train) 
Scaled_X_test= Scaler.transform(X_test)

# ---------------------- Addressing Data Imbalance using partial SMOTE
Minority_strategy = {'0129 NP PPP Glut_1': 350}
smote1 = SMOTE(sampling_strategy=Minority_strategy, random_state=6)

# ---------------------- Addressing Data Imbalance using full SMOTE
smote2 = SMOTE(random_state=6)

# %%
#####TESTING SMOTE WORKS
#Important: only smote the training dataset
X_train_smote1, Y_train_smote1 = smote1.fit_resample(X_train, Y_train)

#View the smote data
print("Y:\n", SubsetData_Y.value_counts())
print("\nY Training Set:\n",Y_train.value_counts())

#Important: only smote the training dataset
X_train_smote2, Y_train_smote2 = smote2.fit_resample(X_train, Y_train)

#View the smote data
print("\nY SMOTE2 Training Set:\n", Y_train_smote1.value_counts())
print("\nY SMOTE2 Training Set:\n", Y_train_smote2.value_counts())




# %%
# ------------------------------------------------------
# Logistic Regression Classifier on Supertype (Baseline)
#------------------------------------------------------

# Do multinomial regression (on the training data) as there are more than two classes
LR_Model1 = LogisticRegression(solver='lbfgs', random_state=6, penalty=None)
LR_Model1.fit(Scaled_X_train,Y_train)

#Predictions of Y using the testing data:
Logit_Reg_Predictions = LR_Model1.predict(Scaled_X_test)

#Evaluate:
#-----------------balanced accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, Logit_Reg_Predictions))

#Rough Check
print("\n Logistic Regression Predicted Counts:\n", pd.Series(Logit_Reg_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report(Y_test, Logit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#------------------------------------------------------------
#  Logistic Regression on Supertype using balanced class weights
#------------------------------------------------------------
#We attempted a balanced Logistic Regression as we acknowledge that there is imbalance in the data.


# Do logistic regression (on the training data), technically it multinomial LR as there are more than two classes
LR_Model2 = LogisticRegression(solver='lbfgs', class_weight='balanced', random_state=6, penalty=None)
LR_Model2.fit(Scaled_X_train,Y_train)

#Predictions of Y using the testing data:
Bal_Log_Reg_Predictions = LR_Model2.predict(Scaled_X_test)

#Evaluate:
#-----------------Overall Accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, Bal_Log_Reg_Predictions))

#Rough Checks
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y_test: \n", Y_test.value_counts())
print("\n Balanced Logistic Regression Model Prediction Counts:\n", pd.Series(Bal_Log_Reg_Predictions).value_counts())



#----------------Classification Report
ClassificationReport = classification_report(Y_test, Bal_Log_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)


# %%
# ---------------------------------------------------------
# Logistic Regression Classifier on Supertype Hybrid Model
#---------------------------------------------------------

Scaled_X_train_smote1, Y_train_smote1 = smote1.fit_resample(Scaled_X_train, Y_train)



LR_Model3 = LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced", penalty=None)
LR_Model3.fit(Scaled_X_train_smote1,Y_train_smote1)

#Predictions of Y using the testing data:
Logit_Reg_Predictions = LR_Model3.predict(Scaled_X_test)

#Evaluate:
#-----------------balanced accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, Logit_Reg_Predictions))

#Rough Check
print("\n Hybrid Logistic Regression Predicted Counts:\n", pd.Series(Logit_Reg_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report(Y_test, Logit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
# ---------------------------------------------------------
# Logistic Regression Classifier on Supertype FULL SMOTE Model
#---------------------------------------------------------

Scaled_X_train_smote2, Y_train_smote2 = smote2.fit_resample(Scaled_X_train, Y_train)


LR_Model4 = LogisticRegression(solver='lbfgs', random_state=6, penalty=None)
LR_Model4.fit(Scaled_X_train_smote2,Y_train_smote2)

#Predictions of Y using the testing data:
Logit_Reg_Predictions = LR_Model4.predict(Scaled_X_test)

#Evaluate:
#-----------------balanced accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, Logit_Reg_Predictions))

#Rough Check
print("\n Full SMOTE Logistic Regression Predicted Counts:\n", pd.Series(Logit_Reg_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report(Y_test, Logit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
# We now attempt to use polynomial features with balance logistic Regression

Results = [] #store the results
PolyDegs = [2, 3]#trying degree 2 and 3 polynomials
interactions = [True, False]# Interaction only models will give only x:y, x:z and y:z.....Interaction Only False gives (x^2, y^2, z^2 plus x:y...)

for i in PolyDegs:
    for interaction in interactions:
        pipe = Pipeline([
            ('Scaler', StandardScaler()), #scaling (LR is scale sensitive)
            ('Polynomials', PolynomialFeatures(degree=i, interaction_only=interaction)), #get polynomials
            ('Poly_LogitReg', LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced" , penalty=None, max_iter=3000))
        ])#do regression as before
        
        pipe.fit(X_train, Y_train)   #train classifier
        Predictions = pipe.predict(X_test)   #get prdictions
        balanced_accuracy = balanced_accuracy_score(Y_test, Predictions) 
        print(PolyDegs, interaction) # get a table with only the type model and balanced accuracy
        Results.append({                                             
            "Degree": i,
            "Interaction Only": interaction,
            "Balanced_Accuracy": balanced_accuracy
        })
        print("\n======================")#get the classfication report and confusion matrix for the different models
        print("Degree:", i)
        print("Interaction_Only", interaction)

        print("Balanced accuracy:", balanced_accuracy_score(Y_test, Predictions))

        ClassificationReport = classification_report(Y_test, Predictions, output_dict=True)
        ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
        display(ClassificationReportTable)
        
        print("Confusion matrix:")
        ConfusionMatrix = confusion_matrix(Y_test, Predictions)
        plt.figure(figsize=(13,6))
        plt.title("Confusion Matrix", fontsize=18)
        sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues',  xticklabels=LR_Model1.classes_,
            yticklabels=LR_Model1.classes_, annot_kws={"size": 20})
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.ylabel("True Type", fontsize=14)
        plt.xlabel("Predicted Type", fontsize=14)

print(pd.DataFrame(Results))

# %%
#----------------------------------------------------
# Random Forrest Classifier on Supertype (Baseline)
#---------------------------------------------------

#Random Forest does not require that the data be scaled and thus we will use the original observations:


#Execute Random Forrest on  training dataset
RandomForrest1 = RandomForestClassifier(random_state=6)
RandomForrest1.fit(X_train, Y_train)

#Get predictions
RandomForrest_Predictions = RandomForrest1.predict(X_test)

print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y_test:\n", Y_test.value_counts())
print("\n RandomFOrrest Prediction Counts:\n", pd.Series(RandomForrest_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report( Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)


# %%
#**********************************************************************************************************************************************************
# Tuning the number of trees

CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)# 5-fold stratified cross -validation

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]# number of trees explored

#for each number of trees run the model and retrieve its balanced accuracy
for i in Number_Of_Trees:
    RandomForrest_Supertype_Tuning = RandomForestClassifier(random_state=6, n_estimators=i)
    TunedA_score = cross_val_score(RandomForrest_Supertype_Tuning, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)


#optimal number of trees corresponds to the highest balanced accuracy
Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Supertype Classifier)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Supertype Classifier)")
plt.show()


# %%
#----------------------------------------------------
# Random Forrest Classifier on Supertype (Baseline)(tuned)
#---------------------------------------------------

#Random Forest does not require that the data be scaled and thus we will use the original observations:


#Execute Random Forrest on  training dataset
RandomForrest1 = RandomForestClassifier(random_state=6, n_estimators=350)
RandomForrest1.fit(X_train, Y_train)

#Get predictions
RandomForrest_Predictions = RandomForrest1.predict(X_test)

print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y_test:\n", Y_test.value_counts())
print("\n RandomFOrrest Prediction Counts:\n", pd.Series(RandomForrest_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report( Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)


# %%
#-----------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING CLASS WEIGHTS ONLY 
#-----------------------------------------------------------------

# As mentioned previously, there is notable imbalance, in fact, one supertype has more than 10 times the number of observations than another. 
# In order to correct for this we will proceed with oversampling using SMOTE. Nb: A) I have choosen to use oversampling instead of undersampling 
# to avoid loss of useful information. 


RandomForrest2 = RandomForestClassifier(random_state=6, class_weight= "balanced")
RandomForrest2.fit(X_train, Y_train)

#Get predictions
RandomForrest_Predictions = RandomForrest2.predict(X_test)


print("\nPercentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y_test:\n", Y_test.value_counts())
print("\n RandomFOrrest Prediction Counts:\n", pd.Series(RandomForrest_Predictions).value_counts())



#----------------Classification Report
ClassificationReport = classification_report( Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)




# %%
#**********************************************************************************************************************************************************


CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]

for i in Number_Of_Trees:
    RandomForrest_Supertype_Tuning = RandomForestClassifier(random_state=6, n_estimators=i, class_weight= "balanced")
    TunedA_score = cross_val_score(RandomForrest_Supertype_Tuning, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)


Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tunning (MERFISH)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tunning (MERFISH)")
plt.show()


# %%
#---------------------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING CLASS WEIGHTS ONLY(Tuned)
#--------------------------------------------------------------------------- 


RandomForrest2 = RandomForestClassifier(random_state=6, class_weight= "balanced", n_estimators= 500)
RandomForrest2.fit(X_train, Y_train)

#Get predictions
RandomForrest_Predictions = RandomForrest2.predict(X_test)

print("\nPercentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks
print("\n Y: \n", SubsetData_Y.value_counts())
print("\n Y_test:\n", Y_test.value_counts())
print("\n RandomFOrrest Prediction Counts:\n", pd.Series(RandomForrest_Predictions).value_counts())



#----------------Classification Report
ClassificationReport = classification_report( Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)




# %%
#---------------------------------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING HYBRID MODEL (WEIGTHS and PARTIAL SMOTE) 
#---------------------------------------------------------------------------------------

# As mentioned previously, there is notable imbalance, in fact, one supertype has more than 10 times the number of observations than another. 
# In order to correct for this we will proceed with oversampling using SMOTE. Nb: A) I have choosen to use oversampling instead of undersampling 
# to avoid loss of useful information. Partial smote allows the model to learn more about the minority group withouth creating an unsupported 
# reality of supertype count equality.



# ---------------------- Addressing Data Imbalance

#Important: only smote the training dataset
X_train_smote1, Y_train_smote1 = smote1.fit_resample(X_train, Y_train)

#View the smote data to check
print("\nY SMOTE1 Training Set:\n", Y_train_smote1.value_counts())


#Execute Random Forrest on  training dataset
RandomForrest3 = RandomForestClassifier(random_state=6, class_weight="balanced")
RandomForrest3.fit(X_train_smote1, Y_train_smote1)

#Get predictions
RandomForrest_Predictions = RandomForrest3.predict(X_test)

print("\nPercentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks
print("\nY Predictions:\n", pd.Series(RandomForrest_Predictions).value_counts())


#----------------Classification Report

ClassificationReport = classification_report(Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#tunning
pipe = Pipeline([
    ('smote', smote1),
    ('randomforest', RandomForestClassifier(random_state=6, oob_score=True, class_weight="balanced"))
])


CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]

for i in Number_Of_Trees:
    pipe.set_params(randomforest__n_estimators=i)
    TunedA_score = cross_val_score(pipe, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tunning (MERFISH)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tunning (MERFISH)")
plt.show()

# %%
#----------------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING WEIGTHS and PARTIAL SMOTE (Tuned)
#---------------------------------------------------------------------

X_train_smote1, Y_train_smote1 = smote1.fit_resample(X_train, Y_train)

#View the smote data
print("\nY SMOTE Training Set:\n", Y_train_smote1.value_counts())



#Execute Random Forrest on  training dataset
RandomForrest3 = RandomForestClassifier(random_state=6, class_weight="balanced", n_estimators= 600)
RandomForrest3.fit(X_train_smote1, Y_train_smote1)

#Get predictions
RandomForrest_Predictions = RandomForrest3.predict(X_test)


#Rough Checks 
print("\nY Predictions:\n", pd.Series(RandomForrest_Predictions).value_counts())


print("\nPercentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Predictions))


#----------------Classification Report
ClassificationReport = classification_report(Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)

#Though tuning suggested that utilizing 600 tree would be best, using this resulted is a marginal did in balanced 
# accuracy. This supports what the plot reveal,as though when zoomed in there seems to be fluctuation in the balanced 
# accuracy based on the number of trees, when zoomed out to the full scale we see that the curve is flat, suggesting that
#  the variation seen on the truncation level is random noise. 

# %%
#---------------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING FULL SMOTE 
#---------------------------------------------------------------------


#Execute Random Forrest on  training dataset
RandomForrest4 = RandomForestClassifier(random_state=6)
RandomForrest4.fit(X_train_smote2, Y_train_smote2)

#Get predictions
RandomForrest_Predictions = RandomForrest4.predict(X_test)

print("\nPercentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Predictions))

#Rough Checks (use \n to get space before and after print output)
print("\nY:\n", SubsetData_Y.value_counts())
print("\nY Test Set:\n", Y_test.value_counts())
print("\nY Predictions:\n", pd.Series(RandomForrest_Predictions).value_counts())



#----------------Classification Report
ClassificationReport = classification_report(Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
pipe = Pipeline([
    ('smote', smote2),
    ('randomforest', RandomForestClassifier(random_state=6, oob_score=True, class_weight="balanced"))
])


CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]

for i in Number_Of_Trees:
    pipe.set_params(randomforest__n_estimators=i)
    TunedA_score = cross_val_score(pipe, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Supertype Classifier)")
plt.show()

#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Supertype Classifier)")
plt.show()

# %%

#---------------------------------------------------------------------
# RANDOM FORREST CORRECTING FOR IMBALANCE USING FULL SMOTE (tuned)
#---------------------------------------------------------------------

X_train_smote, Y_train_smote = smote2.fit_resample(X_train, Y_train) 


RandomForrest4 = RandomForestClassifier(random_state=6, n_estimators = 400)
RandomForrest4.fit(X_train_smote, Y_train_smote)

RandomForrest_Predictions = RandomForrest4.predict(X_test)

# Print Balanced Accuracy Score
print("\nPercentage Balanced Accuracy for hybrid:\n", (balanced_accuracy_score(Y_test, RandomForrest_Predictions)))

#----------------Classification Report
ClassificationReport = classification_report(Y_test, RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %% [markdown]
# **************************************************************************************

# %% [markdown]
# ## Key Deliverable >>>>> Tuned Classifier of Location to Supertype

# %%
# Best model is the Deg 3 polynomial model with balanced Logit Regression, note that as detailed in our methodology, the best model is selected
# using balanced accuracy which is mathematically unweighted recall.

Supertype_Final_Classifier = Pipeline([
            ('Scaler', StandardScaler()), #scaling (LR is scale sensitive)
            ('Polynomials', PolynomialFeatures(degree=3, interaction_only=False)), #get polynomials
            ('Poly_LogitReg', LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced" , penalty=None, max_iter=3000))
        ])#do regression as before
        
Supertype_Final_Classifier.fit(X_train, Y_train)   #train classifier
Predictions = Supertype_Final_Classifier.predict(X_test)   #get prdictions
balanced_accuracy = balanced_accuracy_score(Y_test, Predictions) 

print("Balanced accuracy:", balanced_accuracy_score(Y_test, Predictions))

ClassificationReport = classification_report(Y_test, Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)
        
latex_table =ClassificationReportTable.to_latex(index=True, float_format="%.3f", caption="Classification report for  Supertype Classifier", 
                                                label="tab:ClassificationReportTable)")
print(latex_table)

print("Confusion matrix:")
ConfusionMatrix = confusion_matrix(Y_test, Predictions)
plt.figure(figsize=(26,6))
plt.title("Confusion Matrix", fontsize=22)
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues',  xticklabels=Supertype_Final_Classifier.named_steps['Poly_LogitReg'].classes_,
            yticklabels=Supertype_Final_Classifier.named_steps['Poly_LogitReg'].classes_, annot_kws={"size": 20})
plt.xticks(rotation=360, fontsize=18)
plt.yticks(fontsize=18)
plt.ylabel("True Type", fontsize=16)
plt.xlabel("Predicted Type", fontsize=16)




# %% [markdown]
# 
# SECTION 2: PREDICTING PROJECTION TYPE USING LOCATION TO PROJECTION CLASSIFIER [SNR DATASET]
# ==============================================================================================================================================

# %%
# load data
ec_snr_data = pd.read_csv("master_detailed_comment.csv")

ec_snr_data.head()
ec_snr_data.info()



# %% [markdown]
# This dataset contains the tracing information for 237 neurons, extracted from 11 brains.
# 
# - `mouseID` indicates the brain each neuron originates from. 
# - `neuronNR` provides each neuron with a unique ID, within its respective brain of origin.
# - `neuron_ID` combines `mouseID` and `neuronNR` into a unique identifier for each neuron in the dataset.
# 
# The projection area variables are distinguished by two possible suffixes: `_endpoint`, and `_length`.
# - `_endpoint`: indicates the number of axon terminals (endpoints) observed in a given projection area, for each neuron.
# - `_length`: indicates the total length of axon observed in a given projection area, for each neuron.
# 
# The `x`, `y`, and `z` coordinates indicate the location of each neuron's cell body within the Allen Atlas Common Coordinate Framework.
# 
# - `injection`: indicates whether a neuron was back-labelled from ORB, or RSP.
# 
# - `proj`: Divides neurons into one of three groups, depending on whether they project to ORB, RSP, or both. 
# 
# Note that we were unable to confidently assign all neurons into a projection group, leading to NaN entries in this column (only 160 non-null entries for `proj`). 
# 
# This dataset describes the projections of neurons in L5a of the Entorhinal Cortex.
# These neurons have been divided into three major groups, depending on whether they project to RSP, ORB, or both.
# 

# %% [markdown]
# *********************************************************************************************************************************************************************************
# Tasks:
# For this dataset will will create a classification model for location to projection type. This dataset has 237 observations however, only 160 observations has a known value for the response variable (projection), denoted Y, as such, 77 observations project types are unknown. We will therefore present the predict projection types with confidence probability of one of the dissertation deliverables. 
# 
# The workfollow is as follows:
# 1. Split Data into known and unknown projection; the cells with unknow projection will be the deployment set, i.e 77 in the deployment set.
# 2. Define X: location coordinate variables
# 3. Define Y: Projection Type
# 4. Split Data into Training and Test. We will use 75:25 ratio such that 120 observations will be in the traing set and 40 observations will be in the test set. 
# 5. Create Random Forrest classifier. Random Forrest was choosen because based on the classifers created in Dataset 1, Random Forrest was the best of them for the coordinate data.
# 6. Train Classiefer
# 7. Test Classifer
# 8. Get predictions for the deployment set and confidence score
# 
# **********************************************************************************************************************************************************************************

# %%

#----------------------1. Split Data into known and unknown projection

#Separate the dataset into Known Projection and Deployment datasets


Known_Projection_Dataset = ec_snr_data.loc[ec_snr_data['proj'].notnull()]
Deployment_Dataset = ec_snr_data.loc[ec_snr_data['proj'].isnull()]

print(Known_Projection_Dataset)
print(Deployment_Dataset)

#--------------------------2. Define Variables
X = Known_Projection_Dataset[['x', 'y', 'z','RSP_endpoint', 'ORB_endpoint']]
Y = Known_Projection_Dataset['proj']

#For deployment dataset
Deployment_X = Deployment_Dataset[['x', 'y', 'z', 'RSP_endpoint', 'ORB_endpoint']]


#---------------------------Split into training and testing sets
#split data into training and test using a 75:25 split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=6, stratify=Y) 
print("\n Y: \n", Y.value_counts())
print("\n Y Test: \n", Y_test.value_counts())
#Results shows that balance is good, no need for oversample/undersampling


# %%
#---------------------
# Logistic Regression
#---------------------


#scale predictors
Scaler = StandardScaler()
Scaled_X_train= Scaler.fit_transform(X_train)
Scaled_X_test= Scaler.fit_transform(X_test)


# Do multinomial regression (on the training data) as there are more than two classes
Proj_LogitReg_Classifier = LogisticRegression(solver='lbfgs', random_state=6, penalty=None)
Proj_LogitReg_Classifier.fit(Scaled_X_train,Y_train)

#Predictions of Y using the testing data:
Proj_Logit_Reg_Predictions = Proj_LogitReg_Classifier.predict(Scaled_X_test)

#Evaluate:
#-----------------Overall Accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, Proj_Logit_Reg_Predictions))

#----------------Classification Report
ClassificationReport = classification_report(Y_test, Proj_Logit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)

ConfusionMatrix = confusion_matrix(Y_test, Proj_Logit_Reg_Predictions)
plt.figure(figsize=(4,4))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=Proj_LogitReg_Classifier.classes_,
            yticklabels=Proj_LogitReg_Classifier.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

# %%

#Random Forrest Classifier on Projection
Proj_RandomForrest = RandomForestClassifier(random_state=6, oob_score=True, n_estimators=100)
Proj_RandomForrest.fit(X_train, Y_train)


#Get predictions
Proj_RandomForrest_Predictions = Proj_RandomForrest.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, Proj_RandomForrest_Predictions))



#----------------Classification Report
ClassificationReport = classification_report( Y_test, Proj_RandomForrest_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)
print(Proj_RandomForrest.oob_score_)


ConfusionMatrix = confusion_matrix(Y_test, Proj_RandomForrest_Predictions)
plt.figure(figsize=(8,4))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=Proj_RandomForrest.classes_,
            yticklabels=Proj_RandomForrest.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")


#Feature Importance (Tells the level of importance each predictor had in the decision making ie how much each
#  variable contributes to model preformance)
Feature_Importances = Proj_RandomForrest.feature_importances_
Indices = np.argsort(Feature_Importances)[::-1]


plt.figure(figsize=(15,5))
plt.title("Feature Importances")
plt.bar(range(Deployment_X.shape[1]), Feature_Importances[Indices], color="Blue", align="center")
plt.xticks(range(Deployment_X.shape[1]), [Deployment_X.columns[i] for i in Indices])
plt.xlim([-1, Deployment_X.shape[1]])
plt.show()

# %% [markdown]
# The algorithm was able to accurate classifier each neuron. The importance matrix suggests mainly the number of enpoints was used to make to decision, however the location coordinates were kept in the model so that in cases where the high-important features are not available the classifer is still functional, though likely with less accuracy.

# %%
#**********************************************************************************************************************************************************
CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)
Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200,250, 300, 350, 400, 500, 600, 700, 800, 900]


for i in Number_Of_Trees:
    RandomForrest_Supertype_Tuning = RandomForestClassifier(random_state=6, n_estimators = i, oob_score = True)
    TunedA_score = cross_val_score(RandomForrest_Supertype_Tuning, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)


Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tunning (MERFISH)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tunning (MERFISH)")
plt.show()


#******************************************************************************************************************************************************************

# %%

#------------------------8. Get predictions for the deployment dataset and confidence score
#Get predictions
Predictions_OF_unknownY = Proj_RandomForrest.predict(Deployment_X)
print(Predictions_OF_unknownY)

#Get confidence/certainty
Probabilities = Proj_RandomForrest.predict_proba(Deployment_X)
Certainty_Score = Probabilities.max(axis=1) #There is a probability assigned to each type, the prediction is based on the type that had the highest probability
print(Certainty_Score)


#Visualize and generate descriptive statistics

#mean certainty score
print("Mean Certainty Score", Certainty_Score.mean().round(2) )
#range of scores


print("Minimum and Maximum Ceratainty", Certainty_Score.min(), Certainty_Score.max())
# Define class intervals (bins)

#Empirical Quantiles of certainty scores
print(np.quantile(Certainty_Score,([0, 0.25, 0.5, 0.75, 1])))
 
#Frequency Table
Bins = [0.48,  0.58, 0.68, 0.96, 1.0  ]
Binned_Scores = pd.cut(Certainty_Score, bins=Bins)
Frequency = Binned_Scores.value_counts().sort_index()
print(Frequency)

#Create new dataframe including the predictitions and their corresponding probabilities
New_DemploymentDataset = Deployment_Dataset
New_DemploymentDataset["Predicted_Projection"] = Predictions_OF_unknownY
New_DemploymentDataset["Certainty Score"] = Certainty_Score
print(New_DemploymentDataset)

#Mean certainity with which the classifier predicted the projection types
print("Mean Certainty_Score", New_DemploymentDataset.groupby("Predicted_Projection")["Certainty Score"].mean())

#Minimum Certainty when assigning to each projection type
print("Min Certainty_Score", New_DemploymentDataset.groupby("Predicted_Projection")["Certainty Score"].min())



# %% [markdown]
# 
# ## Key Deliverable    >>>>> Predicted projections of Nans in the SNR Dataset

# %%

Table_Classifying_Nans = New_DemploymentDataset.groupby("Predicted_Projection")['neuron_ID'].apply(list)
pd.set_option('display.max_colwidth', None)
print(Table_Classifying_Nans)

# %%
#counts of predicted projection types
print(New_DemploymentDataset['Predicted_Projection'].value_counts())


#bar chart showing predictings
sns.countplot(data=New_DemploymentDataset, x='Predicted_Projection', palette="Blues", hue="Predicted_Projection", stat='count')
plt.title('Predictions of misssing projection types')
plt.xlabel('Projection Type')
plt.ylabel('Number of observations')
plt.tight_layout()
plt.show()

# %% [markdown]
# SECTION 3: CLUSTERING IN ORDER TO IDENTIFY MAIN PATTERNS IN CONNECTIVITY IN THE SNR DATA
# ======================================================================================================================================================

# %% [markdown]
# ******************************************************************************************************************************************************
# 
# CLustering to find regions
# 
# Task Workflow:
# 
# 1. Preprocessing: Scale the X [in this case X is the leangth and/or endpoints variables located in the SNR data]
# 2. Do PCA; Length and endpoint are correlated, in order to include both information we do PCA
# 3. Retrieve Principle Components
# 4. Stipulate how much variance you wish to capture and retrieve the appropriate PCs
# 5. Cluster on the retreived PCs
# 6. Deliverable: Compare the The clusters to the supertype of interest; particularly, ascertain which supetypes are present in each cluster
# 7. Run classifier using the clusters found as the response "supertype"
# 8. Evaluate result and discuss if the results are the same, better or worse than the perfformance of the Classifier on the given supertypes of interest.
# 
# ********************************************************************************************************************************************************

# %%
#-------------
#Preprocessing
#-------------

# Make the variables of interest into a dataframe
Features_dataset = ec_snr_data.iloc[:, 2:60]
Features_dataset = Features_dataset.set_index("neuron_ID")
print(Features_dataset)




# %%

#---------------------------------
#Principal Component Analysis
#---------------------------------

# Scaling Features (PCA requires that features are scaled)
Scaler = StandardScaler()
Features_Scaled = Scaler.fit_transform(Features_dataset)

pca = PCA()
Principal_Components = pca.fit_transform(Features_Scaled)

# Find the number of Principal Components that captures 90% or more of the variance 
Cummulative_Variance = np.cumsum(pca.explained_variance_ratio_) 
print(Cummulative_Variance)
Needed_PC = np.argmax(Cummulative_Variance >= 0.90) + 1 #add 1 because python starts to count at 0
print("\n Needed Principal Components: \n", Needed_PC)



# Retrieve PCA
Clustering_PCs = Principal_Components[:, 0:Needed_PC]





# %%
#-----------
#Clustering
#-----------
SilhouetteScores = [np.nan] #to store the silhoutte scores for each K value (Will be used for the Silhoutte Metric)
Sum_Of_Squares = [] #to store the Sum of Squares within each cluster (Will be used for the Elbow Method)

K_Values = range(1, 11) 

for k in K_Values:

    kmeans = KMeans(n_clusters=k, random_state=6, n_init=20)
    Clusters = kmeans.fit_predict(Clustering_PCs)
    
    Sum_Of_Squares.append(kmeans.inertia_)
    
    if k > 1:
        SilHouetteCoefficents = silhouette_score(Clustering_PCs, Clusters)
        SilhouetteScores.append(SilHouetteCoefficents)

    
#print results
print(SilhouetteScores) # Higher Score better
print(Sum_Of_Squares) 

#print Silohoutte Scores 
print(pd.DataFrame(SilhouetteScores))

#plot K value vs Silhoutte Scores
plt.figure(figsize=(7,7))
plt.plot(K_Values, SilhouetteScores, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score (Average Silhouette Coefficient)")
plt.title("Silhouette Scores vs K Values")
plt.show()


#plot for Elbow Method
plt.figure(figsize=(7,7))
plt.plot(K_Values, Sum_Of_Squares, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Within Cluster Sum of Squares")
plt.title("Elbow Method")
plt.show()


# %%
# The above suggests 2 clusters are most appropriate, hence using k=2 gives:
kmeans = KMeans(n_clusters=2, random_state=6, n_init=20) 
Clusters = kmeans.fit_predict(Clustering_PCs)


# %%

plt.scatter(
    Principal_Components[:,1],
    Principal_Components[:,2],
    c = Clusters
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clusters in PCA Space")
plt.show()

# %%
# TSNE compiles the information from all clustering output for each pair of PC 
TSNE = manifold.TSNE()
TSNE.fit(Clustering_PCs)

plt.scatter(
    TSNE.embedding_[:,0],
    TSNE.embedding_[:,1],
    c = Clusters
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clusters in PCA Space")
plt.show()

# %%
# Create Silhouette Blob plot  and  Scatter plots for different k values (aim:
# compare k=2 clustering solution to the k=3 clustering solution)
n_clusters_range = [2,3]

TSNE = manifold.TSNE()
TSNE.fit(Clustering_PCs)

for n_clusters in n_clusters_range:
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=6, n_init=20)
    Clusters = kmeans.fit_predict(Clustering_PCs) #kmean clustering
    
    silhouette_avg = silhouette_score(Clustering_PCs, Clusters) #silhoutte scores and silhputte coefficients
    sample_silhouette_values = silhouette_samples(Clustering_PCs, Clusters)
    
    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.set_size_inches(18, 7)

    # ── LEFT: silhouette plot
    ax1.set_xlim([-0.1, 1])
    ax1.set_ylim([0, len(Clustering_PCs) + (n_clusters + 1) * 10])

    y_lower = 10
    for i in range(n_clusters):
        ith_cluster_silhouette_values = sample_silhouette_values[Clusters == i]
        ith_cluster_silhouette_values.sort()
        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values,
                          facecolor=color, edgecolor=color, alpha=0.7)
        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10

    ax1.axvline(x=silhouette_avg, color="red", linestyle="-", label='Average Silhoutte Coefficient when k=3')
    #ax1.axvline(x=0.322, color="red", linestyle='--', linewidth=2, label='Average Silhouette Coefficient when k=2')
    ax1.set_title("Silhouette plot", fontsize=20)
    ax1.set_xlabel("Silhouette coefficient", fontsize=18)
    ax1.set_ylabel("Cluster label", fontsize=18)
    ax1.set_yticks([])
    ax1.tick_params(axis='both', labelsize=20)
    ax1.set_xticks([-0.1, 0,  0.2,  0.4, 0.6,  0.8, 1])
    ax1.legend()

    # ── RIGHT: t-SNE blob plot  # Scatterplot for the cluster solution
    colors = cm.nipy_spectral(Clusters.astype(float) / n_clusters)
    ax2.scatter(
        TSNE.embedding_[:, 0], TSNE.embedding_[:, 1],
        c=colors, marker=".", s=250, alpha=0.7, edgecolors="k", linewidths=0.3
    )

    legend_elements = [
        Patch(facecolor=cm.nipy_spectral(i / n_clusters), label=f"Cluster {i}")
        for i in range(n_clusters)
    ]
    ax2.legend(handles=legend_elements, title="Cluster", fontsize=18)
    ax2.set_title("Scatterplot", fontsize=20)
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.tick_params(axis='both', labelsize=20)
    plt.suptitle(f"Silhouette analysis with $k$ = {n_clusters}", 
                 fontsize=25, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\Blob Plots for k=2.png", bbox_inches='tight', dpi=300)
    plt.show()
    # note that since the last k value tried by this loop is k=3, the clustering solution that as saved and used in all further analysis is for the k=3. 
    # Python stores the last generated result.

# %%
# brief look into the clusters
counts = pd.Series(Clusters).value_counts() #of neurons in each cluser
percentage = pd.Series(Clusters).value_counts(normalize = True)*100 #subsequent percentages
cluster_composition_table = pd.DataFrame({ "Count": counts, "Percentage (%)": percentage.round(2)})

#To get table in latex:
latex_table = cluster_composition_table.to_latex(index=True, float_format="%.2f", caption="Cluster Composition", label="tab:Cluster Composition)")
print(latex_table)

# %%
# Create New DataFrame with the Predicted Projections, Certainty Score and cluster assigment
New_SNR_Dataset = ec_snr_data.copy()
New_SNR_Dataset["Cluster"] = Clusters
New_SNR_Dataset.head
#print(Predictions_OF_unknownY)
Missing_Proj = New_SNR_Dataset["proj"].isna()
New_SNR_Dataset["Predicted Proj"] = np.nan
New_SNR_Dataset.loc[Missing_Proj, "Predicted Proj"] = Predictions_OF_unknownY
New_SNR_Dataset["Projection(Known or Predicted)"] = (New_SNR_Dataset["proj"].fillna(New_SNR_Dataset["Predicted Proj"]))
New_SNR_Dataset["Projection(Known or Predicted)_labels"] = ( New_SNR_Dataset["Projection(Known or Predicted)"].astype(str))
New_SNR_Dataset.loc[Missing_Proj, "Projection(Known or Predicted)_labels"] = ("Predicted: " + New_SNR_Dataset.loc[Missing_Proj, "Predicted Proj"].astype(str))

#-----clean up the new dataset
New_SNR_Dataset.drop(columns=["Projection"], inplace=True, errors="ignore")
# Rename label column
New_SNR_Dataset.rename(columns={"Projection(Known or Predicted)_labels": "Projection"},inplace=True)
# Remove temporary columns
New_SNR_Dataset.drop(columns=["Predicted Proj", "Projection(Known or Predicted)"],inplace=True)

# Add certainty Scores so that any predicted projections has that included as well
New_SNR_Dataset["Certainty Score"] = np.nan
New_SNR_Dataset.loc[Missing_Proj, "Certainty Score"] = Certainty_Score


# %% [markdown]
# ## Key Delivarble  >>>> Objection 1: Clustering the SNR Neurons

# %%

print(New_SNR_Dataset)

# %%
#Investigate and visualize cluster composition: Projection  Type
Cluster_Summary = pd.crosstab(New_SNR_Dataset["Cluster"], New_SNR_Dataset["Projection"], margins=True)
print("\n Cluster Composition\n", Cluster_Summary)

Broad_Cat = (New_SNR_Dataset["Projection"].str.replace("Predicted: ", "", regex=False))
CompressedCrossTab = pd.crosstab(New_SNR_Dataset["Cluster"],Broad_Cat,normalize="index") * 100
print("\nCompressed Table\n", CompressedCrossTab)



CompressedCrossTab.plot(kind="bar",stacked=True,figsize=(8,5), color = ["navy", "deepskyblue","blue"])
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)
plt.tight_layout()
plt.ylabel("Percentage")
plt.title("Cluster Composition (%)")
plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\Cluster Composition.png", bbox_inches='tight', dpi=300)
plt.show()




# %%
#Creats Heat Map showing the average number of endpoints and average lengths in each projection region in the clusters

plt.rcParams.update({'font.size': 18})#to get the axis labels bigger
EndpointColumns = New_SNR_Dataset.filter(like="endpoint") #get endpoint columns #average number of enpoints within region
Cluster_Region_Endpoints = New_SNR_Dataset.groupby("Cluster")[EndpointColumns.columns].mean() # for each cluster get the mean number of enpoints for each region

plt.figure(figsize=(30,4))
sns.heatmap(Cluster_Region_Endpoints, cmap="Purples")
plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\HeatmapCluster_endpoints.png", bbox_inches='tight', dpi=300)
plt.show()


LengthColumns = New_SNR_Dataset.filter(like="length") #get endpoint columns
Cluster_Region_Length = New_SNR_Dataset.groupby("Cluster")[LengthColumns.columns].mean() # for each cluster get the mean length of projections for each region

plt.figure(figsize=(30,4))
sns.heatmap(Cluster_Region_Length, cmap="Reds")
plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\HeatmapCluster_lenghts.png", bbox_inches='tight', dpi=300)
plt.show()


# %% [markdown]
# Note that the length and number of endpoints are correlated so we expect similar behaviour between the 2, as seen in the heatmaps.

# %%
#Neurons with their majority of endpoints in region[i] tend to be in cluster [j]

New_SNR_Dataset["Dominant_region"] = EndpointColumns.idxmax(axis=1)
Dominance_Table = pd.crosstab(New_SNR_Dataset["Cluster"], New_SNR_Dataset["Dominant_region"])
display(Dominance_Table)

plt.figure(figsize=(30, 4))
sns.heatmap(Dominance_Table, cmap="Greens")
plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\Dominant Region.png", bbox_inches='tight', dpi=300)
plt.show


# %%
# Average projection number of overall endpoints per neurons

New_SNR_Dataset["Mean_Endpoints"] = EndpointColumns.mean(axis=1)
plt.figure(figsize=(12,6))
sns.boxplot(x="Cluster", y="Mean_Endpoints", data=New_SNR_Dataset, hue = "Cluster", palette="Blues")
plt.tight_layout
plt.savefig("C:\\Users\\niege\\OneDrive\\Desktop\\Dissertation\\Dissertation 1\\Figures\\Average Number of Endpoints per Neuron_byCluster.png", bbox_inches='tight', dpi=300)
plt.show()


# %% [markdown]
# SECTION 4: LINKING THE IDENTIFIED CLUSTERS WITH CELL BODY COORDINATES (i.e. X,Y,Z LOCATIONS)[SNR DATASET]
# =========================

# %%

#--------------------------2. Define Variables
X = New_SNR_Dataset[['x', 'y', 'z']]
Y = New_SNR_Dataset['Cluster']


#---------------------------Workflow items 4,5,6,7
#split data into training and test using a 75:25 split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=6, stratify=Y) 
print("\n Y: \n", Y.value_counts())
print("\n Y Train: \n", Y_train.value_counts())
print("\n Y Test: \n", Y_test.value_counts())
#Results shows there is imbalance, we will address using oversampling (SMOTE)


# %%
#scale predictors
Scaler = StandardScaler()
Scaled_X_train= Scaler.fit_transform(X_train)
Scaled_X_test= Scaler.transform(X_test)

# As there is class imbalance we address
cluster_counts = np.bincount(Clusters)
sorted_clusters = np.argsort(cluster_counts)  

Minority_strategy2 = {
    sorted_clusters[0]: 50,   # smallest cluster
    sorted_clusters[1]: 64,  # second smallest cluster
}

smote3 = SMOTE(random_state=6, sampling_strategy=Minority_strategy2)
#Important: only smote the training dataset

# %%
# -------------------------------------------------------
# Logistic Regression Classifier on Cluster (Baseline)
#--------------------------------------------------------

# Do multinomial regression (on the training data) as there are more than two classes
Cluster_LogitReg = LogisticRegression(solver='lbfgs', random_state=6, penalty=None)
Cluster_LogitReg.fit(Scaled_X_train,Y_train)

#Predictions of Y using the testing data:
ClusterLogit_Reg_Predictions = Cluster_LogitReg.predict(Scaled_X_test)

#Evaluate:
#-----------------Overall Accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, ClusterLogit_Reg_Predictions))


#----------------Classification Report
ClassificationReport = classification_report(Y_test, ClusterLogit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
# ---------------------------------------------
# Balanced Logistic Regression Classifier on Cluster
#----------------------------------------------


###polynomial feature transformation
# Do multinomial regression (on the training data) as there are more than two classes
Cluster_LogitReg2 = LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced" , penalty=None)
Cluster_LogitReg2.fit(Scaled_X_train,Y_train)

#Predictions of Y using the testing data:
ClusterLogit_Reg_Predictions2 = Cluster_LogitReg2.predict(Scaled_X_test)

#Evaluate:
#-----------------Overall Accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, ClusterLogit_Reg_Predictions2))


#----------------Classification Report
ClassificationReport = classification_report(Y_test, ClusterLogit_Reg_Predictions2, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, ClusterLogit_Reg_Predictions2)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=Cluster_LogitReg2.classes_, yticklabels
            =Cluster_LogitReg2.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")
#To get table in latex:
# latex_table =ClassificationReportTable.to_latex(index=True,
#     float_format="%.3f",
#     caption="Classification report for Logistic Regression model",
#     label="tab:ClassificationReportTable)")

# %%
# ---------------------------------------------------------
# Logistic Regression Classifier on Cluster Hybrid Model
#---------------------------------------------------------


Scaled_X_train_smote3, Y_train_smote3 = smote3.fit_resample(Scaled_X_train, Y_train)


# Do multinomial regression (on the training data) as there are more than two classes
Cluster_LogitReg3 = LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced", penalty=None)
Cluster_LogitReg3.fit(Scaled_X_train_smote3,Y_train_smote3)

#Predictions of Y using the testing data:
ClusterLogit_Reg_Predictions = Cluster_LogitReg3.predict(Scaled_X_test)

#Evaluate:
#-----------------balanced accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, ClusterLogit_Reg_Predictions))

#Rough Check
print("\n Hybrid Logistic Regression Predicted Counts:\n", pd.Series(ClusterLogit_Reg_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report(Y_test, ClusterLogit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
# ---------------------------------------------------------
# Logistic Regression Classifier on Cluster FULL SMOTE Model
#---------------------------------------------------------

Scaled_X_train_smote2, Y_train_smote2 = smote2.fit_resample(Scaled_X_train, Y_train)

# Do multinomial regression (on the training data) as there are more than two classes
Cluster_LogitReg4 = LogisticRegression(solver='lbfgs', random_state=6, penalty=None)
Cluster_LogitReg4.fit(Scaled_X_train_smote2,Y_train_smote2)

#Predictions of Y using the testing data:
ClusterLogit_Reg_Predictions = Cluster_LogitReg4.predict(Scaled_X_test)

#Evaluate:
#-----------------balanced accuracy
print("Percentage Balanced Accuracy:", balanced_accuracy_score(Y_test, ClusterLogit_Reg_Predictions))

#Rough Check
print("\n Full SMOTE Logistic Regression Predicted Counts:\n", pd.Series(ClusterLogit_Reg_Predictions).value_counts())


#----------------Classification Report
ClassificationReport = classification_report(Y_test, ClusterLogit_Reg_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
Results = [] #store the results
PolyDegs = [2, 3]#trying degree 2 and 3 polynomials
interactions = [True, False]# Interaction only models will give only x:y, x:z and y:z.....Interaction Only False gives (x^2, y^2, z^2 plus x:y...)

for i in PolyDegs:
    for interaction in interactions:
        pipe = Pipeline([
            ('Scaler', StandardScaler()), #scaling (LR is scale sensitive)
            ('Polynomials', PolynomialFeatures(degree=i, interaction_only=interaction)), #get polynomials
            ('Cluster_LogitReg3', LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced" , penalty=None, max_iter=3000))
        ])#do regression as before
        
        pipe.fit(X_train, Y_train)   #train classifier
        Predictions = pipe.predict(X_test)   #get prdictions
        balanced_accuracy = balanced_accuracy_score(Y_test, Predictions) 
        print(PolyDegs, interaction) #this part i did to get a table with only the type model and balanced accuracy
        Results.append({                                             
            "Degree": i,
            "Interaction Only": interaction,
            "Balanced_Accuracy": balanced_accuracy
        })
        print("\n======================")#this part makes me able to get the classfication report and confusion matrix for the different models
        print("Degree:", i)
        print("Interaction_Only", interaction)

        print("Balanced accuracy:", balanced_accuracy_score(Y_test, Predictions))

        ClassificationReport = classification_report(Y_test, Predictions, output_dict=True)
        ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
        display(ClassificationReportTable)
        
        print("Confusion matrix:")
        ConfusionMatrix = confusion_matrix(Y_test, Predictions)
        plt.figure(figsize=(13,6))
        plt.title("Confusion Matrix", fontsize=18)
        sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues',  xticklabels=Cluster_LogitReg2.classes_,
            yticklabels=Cluster_LogitReg2.classes_, annot_kws={"size": 20})
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.ylabel("True Cluster", fontsize=14)
        plt.xlabel("Predicted Cluster", fontsize=14)

print(pd.DataFrame(Results))

# %%


# %%
#--------------------------------
# Random Forrest Baseline
#-------------------------------


#Random Forrest Classifier on Projection
RandomForrest_Cluster = RandomForestClassifier(random_state=6)
RandomForrest_Cluster.fit(X_train, Y_train)


#Get predictions
RandomForrest_Cluster_Predictions = RandomForrest_Cluster.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster.classes_, yticklabels
            =RandomForrest_Cluster.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#**********************************************************************************************************************************************************
# Tuning

CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)#Stratified 5-fold Cross Validation
Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450]# Number of trees explored

#for each number of trees run the model and get the balanced accuracy
for i in Number_Of_Trees:
    RandomForrest_Supertype_Tuning = RandomForestClassifier(random_state=6, n_estimators = i, oob_score = True)
    TunedA_score = cross_val_score(RandomForrest_Supertype_Tuning, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

#the optimal number of trees is based on the number which achieves the highest balanced accuracy
Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting results
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Projection Cluster)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Projection Cluster)")
plt.show()


# %%
#--------------------------------
# Random Forrest Baseline (tuned)
#-------------------------------


#Random Forrest Classifier on Projection
RandomForrest_Cluster = RandomForestClassifier(random_state=6, n_estimators=150)
RandomForrest_Cluster.fit(X_train, Y_train)


#Get predictions
RandomForrest_Cluster_Predictions = RandomForrest_Cluster.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster.classes_, yticklabels
            =RandomForrest_Cluster.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#--------------------------------
# Random Forrest using class weights ONLY
#-------------------------------


#Random Forrest Classifier on Projection
RandomForrest_Cluster1 = RandomForestClassifier(random_state=6, class_weight="balanced")
RandomForrest_Cluster1.fit(X_train, Y_train)


#Get predictions
RandomForrest_Cluster_Predictions = RandomForrest_Cluster1.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster1.classes_, yticklabels
            =RandomForrest_Cluster1.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#**********************************************************************************************************************************************************
# Tuning

CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)#Stratified 5-fold Cross Validation
Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450]# Number of trees explored

#for each number of trees run the model and get the balanced accuracy
for i in Number_Of_Trees:
    RandomForrest_Supertype_Tuning = RandomForestClassifier(random_state=6, n_estimators = i, class_weight="balanced", oob_score = True)
    TunedA_score = cross_val_score(RandomForrest_Supertype_Tuning, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

#the optimal number of trees is based on the number which achieves the highest balanced accuracy
Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting results
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Projection Cluster)")
plt.show()
#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Projection Cluster)")
plt.show()


# %%
#--------------------------------
# Random Forrest using class weights ONLY
#-------------------------------


#Random Forrest Classifier on Projection
RandomForrest_Cluster1 = RandomForestClassifier(random_state=6, class_weight="balanced", n_estimators=250)
RandomForrest_Cluster1.fit(X_train, Y_train)


#Get predictions
RandomForrest_Cluster_Predictions = RandomForrest_Cluster1.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster1.classes_, yticklabels
            =RandomForrest_Cluster1.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#--------------------------------
# Random Forrest using Hybrid Method
#-------------------------------

# As there is class imbalance we address
cluster_counts = np.bincount(Clusters)
sorted_clusters = np.argsort(cluster_counts)  

Minority_strategy2 = {
    sorted_clusters[0]: 50,   # smallest cluster
    sorted_clusters[1]: 64,  # second smallest cluster
}

smote3 = SMOTE(random_state=6, sampling_strategy=Minority_strategy2)
#Important: only smote the training dataset
X_train_smote_cluster, Y_train_smote_cluster = smote3.fit_resample(X_train, Y_train) 

#View the smote data
print("\nY Training Set:\n", Y_train.value_counts())
print("\nY SMOTE Training Set:\n", Y_train_smote_cluster.value_counts())



#Classifier
RandomForrest_Cluster2 = RandomForestClassifier(random_state=6, class_weight="balanced")
RandomForrest_Cluster2.fit(X_train_smote_cluster, Y_train_smote_cluster)


#Get predictions
RandomForrest_Cluster_Predictions2 = RandomForrest_Cluster2.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions2))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions2).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions2)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster2.classes_, yticklabels
            =RandomForrest_Cluster2.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions2))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions2, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#--------------------- Tunning using Grid Search



pipe = Pipeline([
    ('smote', smote3),
    ('randomforest', RandomForestClassifier(random_state=6, oob_score=True, class_weight="balanced"))
])

CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450]

for i in Number_Of_Trees:
    pipe.set_params(randomforest__n_estimators=i)
    TunedA_score = cross_val_score(pipe, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Projection Cluster Classifier)")
plt.show()

#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Projection Cluster classifer)")
plt.show()

# %%
#--------------------------------
# Random Forrest using Hybrid Method (tuned)
#-------------------------------

# As there is class imbalance we address
cluster_counts = np.bincount(Clusters)
sorted_clusters = np.argsort(cluster_counts)  

Minority_strategy2 = {
    sorted_clusters[0]: 50,   # smallest cluster
    sorted_clusters[1]: 64,  # second smallest cluster
}

smote3 = SMOTE(random_state=6, sampling_strategy=Minority_strategy2)
#Important: only smote the training dataset
X_train_smote_cluster, Y_train_smote_cluster = smote3.fit_resample(X_train, Y_train) 

#View the smote data
print("\nY Training Set:\n", Y_train.value_counts())
print("\nY SMOTE Training Set:\n", Y_train_smote_cluster.value_counts())



#Classifier
RandomForrest_Cluster2 = RandomForestClassifier(random_state=6, class_weight="balanced", n_estimators=200)
RandomForrest_Cluster2.fit(X_train_smote_cluster, Y_train_smote_cluster)


#Get predictions
RandomForrest_Cluster_Predictions2 = RandomForrest_Cluster2.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions2))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions2).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions2)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster2.classes_, yticklabels
            =RandomForrest_Cluster2.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions2))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions2, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#--------------------------------
# Random Forrest using FULL SMOTE
#-------------------------------

#Important: only smote the training dataset
smote2 = SMOTE(random_state=6)
X_train_smote_cluster, Y_train_smote_cluster = smote2.fit_resample(X_train, Y_train) #Smote 2 was defined earlier as well

#View the smote data
print("\nY Training Set:\n", Y_train.value_counts())
print("\nY SMOTE Training Set:\n", Y_train_smote_cluster.value_counts())




#Random Forrest Classifier on Projection
RandomForrest_Cluster3 = RandomForestClassifier(random_state=6)
RandomForrest_Cluster3.fit(X_train_smote_cluster, Y_train_smote_cluster)


#Get predictions
RandomForrest_Cluster_Predictions3 = RandomForrest_Cluster3.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions3))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions3).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions3)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster3.classes_, yticklabels
            =RandomForrest_Cluster3.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions3))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions3, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %%
#--------------------- Tunning using Grid Search



pipe = Pipeline([
    ('smote', smote2),
    ('randomforest', RandomForestClassifier(random_state=6, oob_score=True, class_weight="balanced"))
])

CrossVal = StratifiedKFold(n_splits=5, random_state=6, shuffle=True)

Tuned_Bal_Accuracy_Score = []
Number_Of_Trees = [100, 150, 200, 250, 300, 350, 400, 450]

for i in Number_Of_Trees:
    pipe.set_params(randomforest__n_estimators=i)
    TunedA_score = cross_val_score(pipe, X_train, Y_train, cv=CrossVal, scoring= "balanced_accuracy").mean()
    Tuned_Bal_Accuracy_Score.append(TunedA_score)

Best_Score = Number_Of_Trees[np.argmax(Tuned_Bal_Accuracy_Score)]
print(Best_Score)
#plotting
#Truncated Y axis
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.title("Tuning (Projection Cluster Classifier)")
plt.show()

#Fzoomed out
#further investigate the plot by zooming out to see if its noise
plt.plot(Number_Of_Trees, Tuned_Bal_Accuracy_Score, marker='o')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("CV Balanced Accuracy")
plt.ylim(0,1)
plt.title("Tuning (Projection Cluster Classifier)")
plt.show()

# %%
#--------------------------------
# Random Forrest using FULL SMOTE
#-------------------------------

#Important: only smote the training dataset
smote2 = SMOTE(random_state=6)
X_train_smote_cluster, Y_train_smote_cluster = smote2.fit_resample(X_train, Y_train) #Smote 2 was defined earlier as well

#View the smote data
print("\nY Training Set:\n", Y_train.value_counts())
print("\nY SMOTE Training Set:\n", Y_train_smote_cluster.value_counts())




#Random Forrest Classifier on Projection
RandomForrest_Cluster3 = RandomForestClassifier(random_state=6, n_estimators=250)
RandomForrest_Cluster3.fit(X_train_smote_cluster, Y_train_smote_cluster)


#Get predictions
RandomForrest_Cluster_Predictions3 = RandomForrest_Cluster3.predict(X_test)

print("\n Percentage Balanced Accuracy:\n", balanced_accuracy_score(Y_test, RandomForrest_Cluster_Predictions3))

#Rough Checks
print("\n Predictions:\n", pd.Series(RandomForrest_Cluster_Predictions3).value_counts())


#Confusion Matrix and plot
ConfusionMatrix = confusion_matrix(Y_test, RandomForrest_Cluster_Predictions3)
plt.figure(figsize=(3,3))
plt.title("Confusion Matrix")
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues', xticklabels=RandomForrest_Cluster3.classes_, yticklabels
            =RandomForrest_Cluster3.classes_ )
plt.ylabel("True Type")
plt.xlabel("Predicted Type")

#----------------Classification Report
print("Classification Report:", classification_report(Y_test, RandomForrest_Cluster_Predictions3))
ClassificationReport = classification_report( Y_test, RandomForrest_Cluster_Predictions3, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)



# %% [markdown]
# ## Key Deliverable  >>>>> Final Classifier linking location to cluster

# %% [markdown]
# The best model is proven to be the balanced Logistic Regression which achieves an accuracy of 93%. As a result this is our selected model. The model is restated hare for ease of access:
# 

# %%
# Best model is the Deg 3 polynomial model with balanced Logit Regression, note that as detailed in our methodology, the best model is selected
# using balanced accuracy which is mathematically unweighted recall.

Cluster_Final_Classifier = Pipeline([
            ('Scaler', StandardScaler()), #scaling (LR is scale sensitive)
            ('Polynomials', PolynomialFeatures(degree=3, interaction_only=False)), #get polynomials
            ('Poly_LogitReg', LogisticRegression(solver='lbfgs', random_state=6, class_weight="balanced" , penalty=None, max_iter=3000))
        ])#do regression as before
        
Cluster_Final_Classifier.fit(X_train, Y_train)   #train classifier
Predictions = Cluster_Final_Classifier.predict(X_test)   #get prdictions
balanced_accuracy = balanced_accuracy_score(Y_test, Predictions) 

print("Balanced accuracy:", balanced_accuracy_score(Y_test, Predictions))

ClassificationReport = classification_report(Y_test, Predictions, output_dict=True)
ClassificationReportTable = pd.DataFrame(ClassificationReport).transpose().round(3)
display(ClassificationReportTable)
        
latex_table =ClassificationReportTable.to_latex(index=True, float_format="%.3f", caption="Classification report for  Cluster Classifier", 
                                                label="tab:ClassificationReportTable)")
print(latex_table)

print("Confusion matrix:")
ConfusionMatrix = confusion_matrix(Y_test, Predictions)
plt.figure(figsize=(26,6))
plt.title("Confusion Matrix", fontsize=22)
sns.heatmap(ConfusionMatrix, annot=True, fmt='d', cmap='Blues',  xticklabels=Cluster_Final_Classifier.named_steps['Poly_LogitReg'].classes_,
            yticklabels=Cluster_Final_Classifier.named_steps['Poly_LogitReg'].classes_, annot_kws={"size": 20})
plt.xticks(rotation=360, fontsize=18)
plt.yticks(fontsize=18)
plt.ylabel("True Type", fontsize=16)
plt.xlabel("Predicted Type", fontsize=16)

# %% [markdown]
# SECTION 5: LINKING SUPERTYPE TO THE IDENTIFIED CLUSTERS THROUGH THE NEURONS' CELL BODY COORDINATES (i.e X,Y,Z LOCATIONS)
# ===================================================================================

# %% [markdown]
# ****************************************************************************************************************
# NB. From this point forward we will call Cluster 0 'Orb Projections' since all neuron in this cluster project to Orb or both and Cluster 1 will be deemed Rsp as the majority go to Rsp or both with the exception of 16% which go to the Orb only.
# 
# ***************************************************************************************************************

# %% [markdown]
# SNR Cluster to Supertype

# %%
#------------------- Get the neurons corresponding to each projection type and their locations

#Get the neurons belonging to each group

Cluster0_neurons = New_SNR_Dataset [New_SNR_Dataset["Cluster"] == 0]
Cluster1_neurons = New_SNR_Dataset[New_SNR_Dataset["Cluster"] == 1]
Cluster2_neurons = New_SNR_Dataset[New_SNR_Dataset["Cluster"] == 2]



#Get their locations

Cluster0_X = Cluster0_neurons[['x', 'y', 'z']]
Cluster1_X = Cluster1_neurons[['x', 'y', 'z']]
Cluster2_X = Cluster2_neurons[['x', 'y', 'z']]

#relabel the columns so they match the variable names used in the classifier

Cluster0_X = Cluster0_X.rename(columns={"x": "x_ccf", "y": "y_ccf", "z": "z_ccf"})
Cluster1_X = Cluster1_X.rename(columns={"x": "x_ccf", "y": "y_ccf", "z": "z_ccf"})
Cluster2_X = Cluster2_X.rename(columns={"x": "x_ccf", "y": "y_ccf", "z": "z_ccf"})
# RUn the above locations through the Location-Supertype Classifier
Cluster0_predicted_type = Supertype_Final_Classifier.predict(Cluster0_X)
Cluster1_predicted_type = Supertype_Final_Classifier.predict(Cluster1_X)
Cluster2_predicted_type = Supertype_Final_Classifier.predict(Cluster2_X)
#print(Orb_proj_predicted_type)

# %%
#Create new dataframe with the neccessary neuron IDs, their Cluster and Predicted Supertype and Certainty score.

#Get confidence/certainty


Prediction_Probabilities_Cluster0 = Supertype_Final_Classifier.predict_proba(Cluster0_X)
Certainty_Score_Cluster0 = Prediction_Probabilities_Cluster0.max(axis=1) 


Prediction_Probabilities_Cluster1 = Supertype_Final_Classifier.predict_proba(Cluster1_X)
Certainty_Score_Cluster1 = Prediction_Probabilities_Cluster1.max(axis=1) 


Prediction_Probabilities_Cluster2 = Supertype_Final_Classifier.predict_proba(Cluster2_X)
Certainty_Score_Cluster2 = Prediction_Probabilities_Cluster2.max(axis=1)

#Create Datafram/table

# print(list(Cluster0_neurons.columns))
Dataset1 = Cluster0_neurons[['mouseID', 'neuronNR', 'neuron_ID']]
Dataset1["Predicted Supertype"] = Cluster0_predicted_type
Dataset1["Certainty Score"] = Certainty_Score_Cluster0

Dataset2 = Cluster1_neurons[['mouseID', 'neuronNR', 'neuron_ID']]
Dataset2["Predicted Supertype"] = Cluster1_predicted_type
Dataset2["Certainty Score"] = Certainty_Score_Cluster1

Dataset3 = Cluster2_neurons[['mouseID', 'neuronNR', 'neuron_ID']]
Dataset3["Predicted Supertype"] = Cluster2_predicted_type
Dataset3["Certainty Score"] = Certainty_Score_Cluster2


# %% [markdown]
# ## Key Deliverables  >>>>>>   Supertypes within each identified clusters

# %%

SNR_Predicted_Supertypes = pd.concat([Dataset1,Dataset2, Dataset3], ignore_index = True)

display(SNR_Predicted_Supertypes)

# %%
# Aside: Certainty Scores for predictions to supertypes
SuperTypeColour = { '0010 L5/6 IT TPE-ENT Glut_4':"cornflowerblue", '0007 L5/6 IT TPE-ENT Glut_1':"deepskyblue",
                   '0008 L5/6 IT TPE-ENT Glut_2':"steelblue", '0129 NP PPP Glut_1':"blue"}

#Cluster0
plt.figure(figsize=(22,5))
sns.boxplot(x="Predicted Supertype", y="Certainty Score", data=Dataset1, hue = "Predicted Supertype", palette = SuperTypeColour)
plt.tight_layout
plt.title("Certainty Scores for predictions within Cluster 0")
plt.show()

#Cluster1
plt.figure(figsize=(22,5))
sns.boxplot(x="Predicted Supertype", y="Certainty Score", data=Dataset2, hue = "Predicted Supertype", palette = SuperTypeColour)
plt.title("Certainty Scores for predictions within Cluster 1")
plt.tight_layout
plt.show()

#Cluster2
plt.figure(figsize=(22,5))
sns.boxplot(x="Predicted Supertype", y="Certainty Score", data=Dataset3, hue = "Predicted Supertype", palette = SuperTypeColour)
plt.title("Certainty Scores for predictions within Cluster 2")
plt.tight_layout
plt.show()


# %%
# Cluster 0
print(Certainty_Score_Cluster0.mean())
print(Certainty_Score_Cluster0.min())

# Cluster 1
print(Certainty_Score_Cluster1.mean())
print(Certainty_Score_Cluster1.min())


# Cluster 2
print(Certainty_Score_Cluster2.mean())
print(Certainty_Score_Cluster2.min())

# %%
# Frequency of Supertype in each cluster
print("\n Neurons projecting to the front of the brain:\n", round(pd.Series(Cluster0_predicted_type).value_counts()))
print("\n Neurons projecting to the back of the brain:\n", round(pd.Series(Cluster1_predicted_type).value_counts()))
print("\n Neurons projecting to the back of the brain:\n", round(pd.Series(Cluster2_predicted_type).value_counts()))


# Percenatges correspondig to the above frequencies
Percentage_Cluster0 =round(pd.Series(Cluster0_predicted_type).value_counts(normalize = True)*100, 2)
Percentage_Cluster1 = round(pd.Series(Cluster1_predicted_type).value_counts(normalize = True)*100, 2)
Percentage_Cluster2 = round(pd.Series(Cluster2_predicted_type).value_counts(normalize = True)*100, 2)


#------Bar Graphs:

#Cluster0
fig, ax = plt.subplots(figsize=(18, 5))
ax.bar(Percentage_Cluster0.index.astype(str), Percentage_Cluster0.values, color = "powderblue", edgecolor = "black")

for i, value in enumerate(Percentage_Cluster0.values): #------------Used AI to help me get the data labels on the plot
    ax.text(
        i,
        value + 1,
        f"{value:.1f}%",
        ha="center"
    )
ax.set_ylabel("Percentage")
ax.set_xlabel("Predicted Supertype")
ax.set_ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()
plt.title("Supertype Distribution in Cluster 0")
plt.show()

#Cluster 1
fig, ax = plt.subplots(figsize=(18, 5))
ax.bar(Percentage_Cluster1.index.astype(str), Percentage_Cluster1.values, color = "skyblue", edgecolor = "black")

for i, value in enumerate(Percentage_Cluster1.values): #------------Used AI to help me get the data labels on the plot
    ax.text(
        i,
        value + 1,
        f"{value:.1f}%",
        ha="center"
    )
ax.set_ylabel("Percentage")
ax.set_xlabel("Predicted Supertype")
ax.set_ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()
plt.title("Supertype Distribution in Cluster 1")
plt.show()

#Cluster 2
fig, ax = plt.subplots(figsize=(18, 5))
ax.bar(Percentage_Cluster2.index.astype(str), Percentage_Cluster2.values, color = "deepskyblue", edgecolor = "black")

for i, value in enumerate(Percentage_Cluster2.values): #------------Used AI to help me get the data labels on the plot
    ax.text(
        i,
        value + 1,
        f"{value:.1f}%",
        ha="center"
    )
ax.set_ylabel("Percentage")
ax.set_xlabel("Predicted Supertype")
ax.set_ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()
plt.title("Supertype Distribution in Cluster 2")
plt.show()

# %%
#Double check that the percentages match
print(Percentage_Cluster0)
print(Percentage_Cluster1)
print(Percentage_Cluster2)

# %%
#counts of predicted projection types
print(SNR_Predicted_Supertypes['Predicted Supertype'].value_counts())

#percetanges
print(SNR_Predicted_Supertypes['Predicted Supertype'].value_counts(normalize=True)*100)

#bar chart showing predictings
plt.figure(figsize=(20,5))
sns.countplot(data=SNR_Predicted_Supertypes, x='Predicted Supertype', palette="Spectral", hue="Predicted Supertype", stat="percent")
plt.title('Distribution of Supertype in the SNR dataset')
plt.xlabel('Supertype')
plt.ylim(0,100)
plt.ylabel('Percentage')
plt.tight_layout()
plt.show()

# %%
print(SNR_Predicted_Supertypes['Certainty Score'].describe())

# %% [markdown]
# 
# EDA
# ====

# %% [markdown]
# **********************************************************************************************
# 
# Visualizing distribution of projection type for regions found to have strong connectivity

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='RSP_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='RSP_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='AMY_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='AMY_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='VIS_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='VIS_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='STRd_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='STRd_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='STRv_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='STRv_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='HIP_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='HIP_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Visualize the distribution of end points and lengths colored by projection type
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.histplot(data=ec_snr_data, x='VIS_endpoint', hue='proj', multiple='dodge', ax=axes[0])
sns.histplot(data=ec_snr_data, x='VIS_length', hue='proj', multiple='dodge', ax=axes[1])
plt.tight_layout()
plt.show()

# %%
#EDA
# Pairsplot based on the feature: location (x, y and z coordinates) colour by supertype
X_merf_forpairsplot = NewData[['x_ccf', 'y_ccf', 'z_ccf', "supertype"]]
sns.pairplot(X_merf_forpairsplot, hue= "supertype")

# %%
# Pairsplot based on the feature: location (x, y and z coordinates) colour by Cluster
X_forpairsplot = New_SNR_Dataset[['x', 'y', 'z', "Cluster"]]
sns.pairplot(X_forpairsplot, hue= "Cluster")

# %%
# Brainrender Visuzliation
Cluster0_points = Points(np.array(Cluster0_neurons[['x', 'y', 'z']]),
                     radius=40, colors="blue")

Cluster1_points = Points(np.array(Cluster1_neurons[['x', 'y', 'z']]),
                     radius=40, colors="red")

Cluster2_points = Points(np.array(Cluster2_neurons[['x', 'y', 'z']]),
                     radius=40, colors="green")



# Create a brainrender scene
scene = Scene(atlas_name="allen_mouse_25um", title="SNR Data Visualization")

# add neurons
scene.add(Cluster0_points)
scene.add(Cluster1_points)
scene.add(Cluster2_points)


# add canonial MEC and LEC region meshes
lec = scene.add_brain_region("ENTl", alpha=0.1, color="blue")
mec = scene.add_brain_region("ENTm", alpha=0.1, color="blue")


scene.add(lec)
scene.add(mec)


# Render
scene.render()

# %%
# Brainrender Visuzliation


S0010_neurons = NewData[NewData["supertype"] == '0010 L5/6 IT TPE-ENT Glut_4']
S0007_neurons = NewData[NewData["supertype"] == '0007 L5/6 IT TPE-ENT Glut_1']
S0008_neurons = NewData[NewData["supertype"] == '0008 L5/6 IT TPE-ENT Glut_2']
S0129_neurons = NewData[NewData["supertype"] == '0129 NP PPP Glut_1']


S0010_neurons_points = Points(np.array(S0010_neurons[['x_ccf', 'y_ccf', 'z_ccf']]),
                     radius=40, colors="green")

S0007_neurons_points = Points(np.array(S0007_neurons[['x_ccf', 'y_ccf', 'z_ccf']]),
                     radius=40, colors="blue")

S0008_neurons_points = Points(np.array(S0008_neurons[['x_ccf', 'y_ccf', 'z_ccf']]),
                     radius=40, colors="orange")

S0129_neurons_points = Points(np.array(S0129_neurons[['x_ccf', 'y_ccf', 'z_ccf']]),
                     radius=40, colors="red")

# Create a brainrender scene
scene = Scene(atlas_name="allen_mouse_25um", title="Merfish Data Visualization")

# add neurons
scene.add(S0008_neurons_points)
scene.add(S0007_neurons_points)
scene.add(S0010_neurons_points)
scene.add(S0129_neurons_points)


# add canonial MEC and LEC region meshes
lec = scene.add_brain_region("ENTl", alpha=0.1, color="blue")
mec = scene.add_brain_region("ENTm", alpha=0.1, color="blue")


scene.add(lec)
scene.add(mec)


# Render
scene.render()

# %%
# Brainrender Visuzliation



# Create a brainrender scene
scene = Scene(atlas_name="allen_mouse_25um", title="Main Patterns in Connectivity by Cluster Visualization")








#---------------------------------------------------------------------------------------------------------WHERE THE NEURONS MAIN CONNECTIVITY IS

#Cluster 0

# Amygdala, Striatum Dorsal & Ventral — Blue
#==========================
#Had to research the parts of the amygalda as brain render said it doesnt have
#a specific region by that name. These are what research suggested were apart of 
# the Amygalda, may not be 100% accurate
scene.add_brain_region("BLA", alpha=0.6, color="blue")
scene.add_brain_region("CEA", alpha=0.6, color="blue")
scene.add_brain_region("MEA", alpha=0.6, color="blue")
scene.add_brain_region("COA", alpha=0.6, color="blue")
scene.add_brain_region("IA", alpha=0.6, color="blue")
#==========================
scene.add_brain_region("STRd", alpha=0.6, color="blue")
scene.add_brain_region("STRv", alpha=0.6, color="blue")


#Cluster 1
# Hippocampus — Red
scene.add_brain_region("HIP", alpha=0.6, color="red")


#Cluster 2
# Visual Cortex & Retrosplenial Cortex — Green
scene.add_brain_region("VIS", alpha=0.6, color="green")
scene.add_brain_region("RSP", alpha=0.6, color="green")


# Render
scene.render()

# %%
# Brainrender Visuzliation



# Create a brainrender scene
scene = Scene(atlas_name="allen_mouse_25um", title="Main Patterns in Connectivity by Cluster Visualization")








#---------------------------------------------------------------------------------------------------------WHERE THE NEURONS MAIN CONNECTIVITY IS

#Cluster 0

# Amygdala, Striatum Dorsal & Ventral
#==========================
#Had to research the parts of the amygalda as brain render said it doesnt have
#a specific region by that name. These are what research suggested were apart of 
# the Amygalda, may not be 100% accurate
scene.add_brain_region("BLA", alpha=0.6, color="blue")
scene.add_brain_region("CEA", alpha=0.6, color="blue")
scene.add_brain_region("MEA", alpha=0.6, color="blue")
scene.add_brain_region("COA", alpha=0.6, color="blue")
scene.add_brain_region("IA", alpha=0.6, color="blue")
#==========================

scene.add_brain_region("STRd", alpha=0.6)
scene.add_brain_region("STRv", alpha=0.6)


#Cluster 1
# Hippocampus 
scene.add_brain_region("HIP", alpha=0.6)


#Cluster 2
# Visual Cortex & Retrosplenial Cortex 
scene.add_brain_region("VIS", alpha=0.6)
scene.add_brain_region("RSP", alpha=0.6)



# Render
scene.render()

# %%
# Brainrender Visuzliation



# Create a brainrender scene
scene = Scene(atlas_name="allen_mouse_25um", title="Overall Main Regions of connectivity for SNR Neurons")








#---------------------------------------------------------------------------------------------------------WHERE THE NEURONS MAIN CONNECTIVITY IS

#Cluster 0

# Amygdala, Striatum Dorsal & Ventral 
#==========================
#Had to research the parts of the amygalda as brain render said it doesnt have
#a specific region by that name. These are what research suggested were apart of 
# the Amygalda, may not be 100% accurate
scene.add_brain_region("BLA", alpha=0.6)
scene.add_brain_region("CEA", alpha=0.6)
scene.add_brain_region("MEA", alpha=0.6)
scene.add_brain_region("COA", alpha=0.6)
scene.add_brain_region("IA", alpha=0.6)
#==========================

scene.add_brain_region("STRd", alpha=0.6)
scene.add_brain_region("STRv", alpha=0.6)


#Cluster 1
# Hippocampus
scene.add_brain_region("HIP", alpha=0.6)


#Cluster 2
# Visual Cortex & Retrosplenial Cortex
scene.add_brain_region("VIS", alpha=0.6)
scene.add_brain_region("RSP", alpha=0.6)



# Render
scene.render()


