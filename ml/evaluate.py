"""Independent synthetic holdout; never calls the live-refitting dashboard."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from ml.datasets.generate_synthetic import generate_weather_data
from ml.preprocessing.features import extract_sensor_features, ISO_FEATURE_COLUMNS, CLF_FEATURE_COLUMNS
from ml.training.train import DEFAULT_PARAMS, DEFAULT_CONTAMINATION


def main():
    out = Path('results'); out.mkdir(exist_ok=True)
    train = generate_weather_data(**DEFAULT_PARAMS)
    x = extract_sensor_features(train)
    iso = IsolationForest(n_estimators=150, contamination=DEFAULT_CONTAMINATION, random_state=42).fit(x[ISO_FEATURE_COLUMNS])
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(x[CLF_FEATURE_COLUMNS], train.ground_truth)
    frames = []
    configs = []
    for seed in range(43, 48):
        rng = np.random.default_rng(seed)
        params = dict(DEFAULT_PARAMS, seed=seed, spike_idx=int(rng.integers(30,130)), frozen_idx=int(rng.integers(160,270)), drift_idx=int(rng.integers(310,440)))
        configs.append(params)
        test = generate_weather_data(**params)
        z = extract_sensor_features(test)
        flagged = iso.predict(z[ISO_FEATURE_COLUMNS]) == -1
        fault = rf.predict(z[CLF_FEATURE_COLUMNS])
        frames.append(pd.DataFrame(dict(seed=seed, hour=test.hour_index, truth=test.ground_truth, flagged=flagged, rf_prediction=fault, diagnosis=np.where(flagged,fault,'Normal'))))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out/'holdout_predictions.csv', index=False)
    labels = ['Normal','Spike','Frozen','Drift']
    reports = {'binary_detection':classification_report(data.truth!='Normal',data.flagged,labels=[False,True],target_names=['Normal','Fault'],output_dict=True,zero_division=0)}
    for name,col in [('rf_only','rf_prediction'),('gated_pipeline','diagnosis')]:
        reports[name]=classification_report(data.truth,data[col],labels=labels,output_dict=True,zero_division=0)
        cm=confusion_matrix(data.truth,data[col],labels=labels)
        pd.DataFrame(cm,index=labels,columns=labels).to_csv(out/f'{name}_confusion.csv')
        fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,colorbar=False); ax.set_title(name.replace('_',' ').title()+' — synthetic holdout'); fig.tight_layout(); fig.savefig(out/f'{name}_confusion.png',dpi=160); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(reports,indent=2))
    (out/'protocol.json').write_text(json.dumps(dict(train=DEFAULT_PARAMS,test=configs,contamination=DEFAULT_CONTAMINATION,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)),indent=2))
    print(json.dumps({k:{'macro_f1':v['macro avg']['f1-score'],'accuracy':v['accuracy']} for k,v in reports.items()},indent=2))

if __name__=='__main__':
    main()
