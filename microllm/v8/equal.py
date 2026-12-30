from study import WORK, TRAIN, SEEDS, basename, submit

for seed in SEEDS:
    spec = ('small',seed,215,100)
    fingerprint = [WORK / 'equal_input.sha256']
    deps = []
    for size, pct in [(0,0),(64,100),(215,100)]:
        arm = ('small',seed,size,pct)
        submit(arm, TRAIN, 'fit', fingerprint if size==215 else [], ['.f16','.f32'])
        deps.extend(TRAIN / (basename(*arm) + ext) for ext in ('.f16','.f32'))
    submit(spec, WORK / 'equal', 'equal', fingerprint + deps,
           ['.gates.csv','.read8','.val.csv','.test.csv'])
