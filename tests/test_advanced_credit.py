import pandas as pd
import pytest
from src.advanced_credit import make_demo_data, train_and_evaluate, score_one, FEATURES

def test_demo_data_shape_and_target():
    df=make_demo_data(200)
    assert set(FEATURES).issubset(df.columns)
    assert set(df.DEFAULT.unique())=={0,1}

def test_training_and_prediction():
    bundle=train_and_evaluate(make_demo_data(300))
    assert len(bundle['metrics'])==4
    sample={c:float(make_demo_data(1)[c].iloc[0]) for c in FEATURES}
    result=score_one(bundle['models'][bundle['best_model']],sample)
    assert 0<=result['score']<=1

def test_reject_bad_utilization():
    bundle=train_and_evaluate(make_demo_data(300))
    sample={c:100.0 for c in FEATURES}
    sample['credit_utilization']=120
    with pytest.raises(ValueError): score_one(bundle['models'][bundle['best_model']],sample)
