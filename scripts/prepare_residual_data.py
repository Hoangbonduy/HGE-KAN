"""Export only the repository's exact preprocessing for native Windows GPU runs."""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from data_provider.data_factory import data_provider

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
cfg=SimpleNamespace(seq_len=512,label_len=0,pred_len=96,data='ETTh1',root_path=str(root/'dataset'),
    data_path='ETTh1.csv',features='M',target='OT',embed='timeF',freq='h',seasonal_patterns='Monthly',
    task_name='long_term_forecast',batch_size=32,num_workers=0,augmentation_ratio=0)
arrays={}
for split in ('train','val','test'):
    dataset,_=data_provider(cfg,split)
    assert np.array_equal(dataset.data_x,dataset.data_y)
    arrays[split]=dataset.data_x
with (root/'dataset/ETTh1.csv').open() as file:
    arrays['names']=np.array(next(csv.reader(file))[1:])
args.output.parent.mkdir(parents=True,exist_ok=True)
np.savez(args.output,**arrays)
print('Prepared exact repo ETTh1 scaling:',args.output,flush=True)
