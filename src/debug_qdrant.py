from qdrant_client import QdrantClient
from pprint import pprint

c = QdrantClient(url='http://localhost:6333')
res = c.query_points(collection_name='arxiv_papers', limit=1)
print('type(res)=', type(res))
print('len(res)=', len(res))
first = res[0]
print('type(first)=', type(first))
try:
    print('has attrs:', hasattr(first, 'payload'), hasattr(first, 'score'), hasattr(first, 'id'))
except Exception as e:
    print('attr test error', e)
pprint(first)
