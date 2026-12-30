from study import WORK, TRAIN, submit, basename

NEW = [509,911,1337,2718,5003,7901]
def run():
    for seed in [42,137,*NEW]:
        deps=[WORK/'challenge.sha256',WORK/'equal_input.sha256']
        for kind,kib in [('wide',0),('small',64),('small',215)]:
            spec=kind,seed,kib,100 if kib else 0
            submit(spec,TRAIN,'fit',[WORK/'equal_input.sha256'] if kib==215 else [],
                   ['.f16','.f32'])
            deps.append(TRAIN/(basename(*spec)+'.f16'))
        submit(('small',seed,215,100),WORK/'replication','challenge',deps,['.csv'])

if __name__=='__main__':
    run()
