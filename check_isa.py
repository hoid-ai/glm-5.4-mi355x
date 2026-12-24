"""Check the low operand selectors rejected by LLVM for packed FP32 on gfx950."""
import argparse,hashlib,re,subprocess,tempfile,shutil
from pathlib import Path
def scan(lines):
    kernel="?"; total=0;bad=[]
    for line in lines:
        if match:=re.match(r"^[0-9a-fA-F]+ <(.*)>:",line):kernel=match[1]
        op=re.search(r"\bv_pk_(mul|add|fma)_f32\b",line)
        if not op:continue
        total+=1
        opts=re.search(r"\bop_sel:\[([01, ]+)\]",line)
        if not opts:continue
        sel=list(map(int,opts[1].split(',')))
        if (any(sel[1:3]) if op[1]=='fma' else sel[:2]==[0,1]):
            bad.append((kernel,line.strip()))
    if total==0:print("No packed F32 instructions in disassembly")
    for name,line in bad:print("CHECK",name.split("(")[0][:100],line)
    print("packed",total,"flagged",len(bad))
    return len(bad)
def binary(path,tool):
    path=Path(path).resolve()
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        f=Path(tmp)/"candidate"
        shutil.copyfile(path,f)
        subprocess.run([tool,'--offloading',str(f)],stdout=subprocess.DEVNULL,check=True)
        targets=list(Path(tmp).glob("candidate.*hip*gfx950*"))
        if not targets:raise ValueError("missing gfx950 device binary")
        n=0
        for target in targets:
            p=subprocess.Popen([tool,'-d','--demangle',str(target)],stdout=subprocess.PIPE,text=True)
            n+=scan(p.stdout)
            if p.wait()!=0:raise ValueError("disassembler failed")
        return n
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bins',nargs='+')
    parser.add_argument('--tool',default='/opt/rocm/llvm/bin/llvm-objdump')
    parser.add_argument('--strict',action='store_true')
    a=parser.parse_args()
    n=sum(binary(path,a.tool) for path in a.bins)
    if a.strict and n:raise SystemExit(1)
