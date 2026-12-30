from summarize import WORK, SEEDS, read, vector, write, summarize
import numpy as np

results=[]
for split in ['val','test']:
    cohort=read(WORK/'data'/f'{split}.csv')
    cols={}
    for seed in SEEDS:
        for group,source,fields in [
            ('metrics', f'wide_{seed}_0_0', [('wide','half_core')]),
            ('metrics', f'small_{seed}_64_100', [('small64','half_on')]),
            ('metrics', f'small_{seed}_0_0', [('small','half_core')]),
            ('equal', f'small_{seed}_215_100', [(k,k) for k in
             ['joint_f32','joint_f16','off_f16','swap_f16','q215','frozen_f16','safe_f16']])]:
            rr=read(WORK/group/f'{source}.{split}.csv')
            assert len(rr)==len(cohort)
            assert [int(i['row']) for i in rr]==list(range(len(rr)))
            for name,key in fields:
                cols.setdefault(name,[]).append(vector(rr,key))
    d=summarize(split,cols,[int(i['file']) for i in cohort])
    for a,b in [('wide','joint_f16'),('wide','swap_f16'),('wide','frozen_f16'),
       ('small64','swap_f16'),('joint_f16','swap_f16'),('q215','joint_f16'),
       ('small','off_f16'),('joint_f32','joint_f16'),('small','frozen_f16'),
       ('q215','frozen_f16'),('frozen_f16','safe_f16')]:
        results.append(d(a+'_vs_'+b,a,b))
write(WORK/'matched.csv',results)
