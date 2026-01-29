from qdrant_client import QdrantClient
from pprint import pprint

c = QdrantClient(url='http://localhost:6333')
res = c.query_points(collection_name='arxiv_papers', limit=3)
print('type(res)=', type(res))
print('dir(res)=', dir(res))
if hasattr(res, 'points'):
    print('points type=', type(res.points))
    print('points len=', len(res.points))
    for i, r in enumerate(res.points):
        print('\n--- POINT', i)
        print('type:', type(r))
        try:
            print('attrs:', [a for a in ('id','payload','vector','score') if hasattr(r,a)])
        except Exception as e:
            print('attr check error', e)
        try:
            pprint(r)
        except Exception:
            try:
                pprint(vars(r))
            except Exception as e:
                print('pprint error', e)
