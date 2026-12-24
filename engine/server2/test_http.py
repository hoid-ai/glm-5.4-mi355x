from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import threading
import unittest

from core import Scheduler
from server import httpd
from test_core import Toy, greedy


class TestHTTP(unittest.TestCase):
    def setUp(self):
        self.s=Scheduler(Toy(32768),32768,4096,1024,8,128)
        self.server=httpd('127.0.0.1',0,self.s,3,None,lambda v:' '.join(map(str,v)))
        self.thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.02})
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.server.engine.commands.put(None)
        self.server.engine.thread.join(1)

    def call(self,path='/generate',payload=None,status=200):
        conn=http.client.HTTPConnection(*self.server.server_address,timeout=10)
        try:
            conn.request('POST' if payload is not None else 'GET',path,
                         None if payload is None else json.dumps(payload))
            res=conn.getresponse()
            self.assertEqual(res.status,status)
            data=res.read()
            if res.getheader('Content-Type')=='text/event-stream':
                messages=data.split(b'\n\n')
                self.assertEqual(messages[-2],b'data: [DONE]')
                msgs=[json.loads(s[6:]) for s in messages[:-2]]
                for prev,cur in zip(msgs,msgs[1:]):
                    self.assertEqual(prev['output_ids'],cur['output_ids'][:len(prev['output_ids'])])
                return msgs[-1]
            return json.loads(data)
        finally:
            conn.close()

    def generate(self,i):
        prompt=list(range(2100+i))
        n=1 if i==0 else i+8
        r=self.call(payload={'input_ids':prompt,'stream':bool(i%2),
                    'sampling_params':{'temperature':0,'max_new_tokens':n,'drafts':i%8}})
        self.assertEqual(r['output_ids'],greedy(prompt,n))
        self.assertEqual(r['meta_info']['finish_reason'],{'type':'length'})
        return r['meta_info']['cached_tokens']

    def test_many(self):
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(self.generate,range(24)))
        self.assertTrue(self.call('/health')['ready'])
        self.generate(12)
        self.assertGreater(self.generate(12),0)
        self.call('/flush_cache')
        self.assertEqual(self.generate(12),0)

    def test_bad(self):
        for ids in ([],['z'],[True],[1.0],[-1],[154856],[154879],[154880],[1]*4096):
            self.call(payload={'input_ids':ids,'sampling_params':{'temperature':0}},status=400)
        self.call(payload={'input_ids':[0],'sampling_params':{'temperature':1}},status=400)
        self.call('/nope',status=404)

    def test_force(self):
        self.s.force_al=2.98
        sp={'temperature':0,'ignore_eos':True,'max_new_tokens':60}
        r=self.call(payload={'input_ids':[1],'sampling_params':sp,'stream':True})
        self.assertEqual(r['meta_info']['synthetic_acceptance'],2.98)
        self.assertEqual(len(r['output_ids']),60)
        sp['ignore_eos']=False
        self.call(payload={'input_ids':[1],'sampling_params':sp},status=400)

    def test_stop(self):
        text=str(greedy([10],4)[1])
        r=self.call(payload={'input_ids':[10],'stream':True,
                    'sampling_params':{'temperature':0,'stop':[text]}})
        self.assertEqual(r['meta_info']['finish_reason'],{'type':'stop'})
        self.assertNotIn(text,r['text'])


if __name__=='__main__':
    unittest.main()
