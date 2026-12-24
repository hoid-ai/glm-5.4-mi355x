"""Fast accumulating renderer for the pinned GLM tokenizer. Per-request object, never shared."""
import hashlib,json
from pathlib import Path

TOKENIZER_SHA='19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d'
def pieces(path):
    src=Path(path).read_bytes()
    if hashlib.sha256(src).hexdigest()!=TOKENIZER_SHA:
        raise ValueError('byte renderer requires the pinned GLM tokenizer')
    t=json.loads(src)
    assert t['decoder']['type']=='ByteLevel' and t['model']['type']=='BPE'
    # Printable byte ranges are represented literally. Other bytes take
    # successive Unicode code points above 255 in the ByteLevel alphabet.
    alphabet={b:b for b in range(256)if 33<=b<=126 or 161<=b<=172 or 174<=b<=255}
    missed=[i for i in range(256)if i not in alphabet]
    for i,b in enumerate(missed):alphabet[256+i]=b
    table=[None]*154856
    for text,i in t['model']['vocab'].items():
        table[i]=bytes(alphabet[ord(c)]for c in text)
    for obj in t['added_tokens']:
        table[obj['id']]=b'' if obj['special'] else obj['content'].encode()
    assert None not in table
    return tuple(table)

class StreamWire:
    """Retain cumulative ASCII token IDs. Text and metadata stay on json.dumps."""
    def __init__(self,table):
        self.data=bytearray()
        self.table=table
        self.size=0
        self.ids=bytearray()
    def __call__(self,ids):
        for i in range(self.size,len(ids)):
            token=ids[i]
            self.data.extend(self.table[token])
            if i:self.ids.extend(b', ')
            self.ids.extend(str(token).encode('ascii'))
        self.size=len(ids)
        return self.data.decode('utf-8',errors='replace')
    def encode(self,msg):
        return (b'data: {"text": '+json.dumps(msg['text']).encode()+
                b', "output_ids": ['+self.ids+
                b'], "meta_info": '+json.dumps(msg['meta_info']).encode()+b'}\n\n')
