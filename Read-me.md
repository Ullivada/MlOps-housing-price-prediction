Create a virtual environment and install dependencies:
 python -m venv .venv
 source .venv/bin/activate
 pip install -r requirements.txt

Run Decision Tree model:
 python train.py
Run Kernel Ridge model:
 python train2.py




misc.py : helper functions (data loading, preprocessing, training, evaluation)
train.py : DecisionTreeRegressor training + evaluation
train2.py: KernelRidge training + evaluation
requirements.txt : Python dependencies
.github/workflows/main.yml : GitHub Actions workflow (present in kernelridge branch)


dtree branch: contains train.py and requirements.txt
kernelridge branch: contains train2.py, plus .github/workflows/main.yml that runs both train.py and train2.py on pushes to kernelridge.
main branch: contains merged files and README.