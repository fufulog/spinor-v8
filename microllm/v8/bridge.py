from study import WORK, TRAIN, available, basename, submit

def run():
    for spec in available():
        if spec[2]:
            continue
        key = basename(*spec)
        submit(spec, WORK/'bridge', 'bridge', [TRAIN / (key+'.f32')],
               ['.gates.csv', '.read8', '.val.csv', '.test.csv'])

if __name__ == '__main__':
    run()
