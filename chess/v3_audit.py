"""Fast offline verification for the third reconstruction. No engine or network required."""
import sys,os,pathlib,json,math,statistics,collections
from v3_project import np,moments,c4,test,triples
from v3_phase_check import direct,raw,chess
from v3_review import summarize,E
def load(name):return json.load(open(E/name))
def mate_pair():
    record=load('chess_pair.json')
    boards=[]
    for name,fen in zip(('won','lost'),record['before']):
        p=chess.Board(fen)
        # 'before' is a piece setup. Use the previous fullmove for an exact FEN round trip.
        p.fullmove_number-=1
        assert p.is_valid()
        p.push_san('g5')
        assert p.fen()==record[name] and not p.is_game_over() and p.is_valid()
        boards.append(p)
    x,y=boards
    assert np.array_equal(direct(x),direct(y))
    z=raw(direct(x))/64
    assert len(list(x.legal_moves))==len(list(y.legal_moves))+1==20
    x.push_san('fxg6#')
    assert x.is_checkmate()
    for move in list(y.legal_moves):
        san=y.san(move)
        y.push(move)
        assert record['proof'][san]=='Rg1#'
        y.push_san('Rg1#')
        assert y.is_checkmate()
        y.pop();y.pop()
    print('Identical H, opposite forced results. E =',z)
def projection():
    results=load('projection.json')
    for n in range(65):moments(n)
    for name,args in [('ordinary',(3,3,3,triples(1),1)),('misere',(3,3,3,triples(-1),-1)),('connect4',(7,6,4,c4(),1))]:
        got=test(*args)
        for grouping in ('all','quiet'):
            assert np.allclose(got[grouping]['mean'],results[name][grouping]['mean'],rtol=0.,atol=1.e-12)
            assert got[grouping]['count']==results[name][grouping]['count']
            assert got[grouping]['tied']==got[grouping]['count']
    arr=np.array([moments(41-(a|b).bit_count())[:,1:] for a,b,_,g in c4() if min(g)!=max(g)])
    print('Mean absolute coefficient error by loop',np.abs(arr-arr[:,:,:,-1:]).mean(axis=(0,1,2)))
    print('Maximum absolute error by loop',np.abs(arr-arr[:,:,:,-1:]).max(axis=(0,1,2)))
def matches():
    files=load('verified/results.json')
    total=0
    for folder,ref in [('paired',files['paired']),('holdout',files['holdout']),('phase',load('phase_results.json'))]:
        data=summarize(E/folder)
        assert set(data)==set(ref)
        for name,d in data.items():
            assert d==ref[name]
            total+=d['n']
    assert total==540
    print('Verified',total,'new games')
if __name__=='__main__':
    mate_pair()
    projection()
    if '--games' in sys.argv:matches()
