"""m1_mawi_extract: MAWI pcap(.gz) -> compact per-packet records for new 443 flows (UDP + TCP).

Purpose : record extraction for the MAWI samplepoint-F analyses (m1 17-Feb check, m2 weekly
          steps-vs-ramps). A small C filter (embedded below, compiled on first use) streams the
          pcap, keeps only flows whose FIRST observed packet is a client->server QUIC long-header
          datagram >= 1200 B (UDP/443) or a bare SYN (TCP/443), and emits the first 30 packets
          (UDP) / SYNs + first 12 data packets (TCP) of each such flow as fixed 92-byte records
          (ts, flow-hash, server address, proto, ipver, dir, tcp flags, L4 payload length,
          first <=56 captured payload bytes). Addresses are Crypto-PAn-anonymized by MAWI;
          the hash is never written to repo outputs.
Inputs  : /home/anatbr/dataset/mawi/samplepoint-F/<YYYYMMDD>.pcap.gz. By default only the first
          PREFIX (2 GiB) compressed bytes are read (= the prefix analysed for every day, also when
          the full file is on disk); --full reads the whole trace.
Outputs : /home/anatbr/dataset/mawi/samplepoint-F/rec/<YYYYMMDD>.rec, or <YYYYMMDD>_full.rec with
          --full (binary, not in repo).
Run     : python scripts/anatomy/m1_mawi_extract.py [--full] 20250210 20250211 ...
"""
import os
import subprocess
import sys
import time

BASE = "/home/anatbr/dataset/mawi/samplepoint-F"
BIN = os.path.join(BASE, "bin", "m1_extract_u30")
PREFIX = 2 * 2**30

C_SRC = r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#pragma pack(push,1)
typedef struct { double ts; uint64_t fkey; uint64_t srv; uint8_t proto, ipver, dir, tflags;
  uint16_t l4len; uint8_t ncap, pad; uint32_t tseq; uint8_t pl[56]; } rec_t;
#pragma pack(pop)
#define HBITS 27
#define UCAP 30
#define HSIZE (1ULL<<HBITS)
static uint64_t *keys; static uint8_t *vals;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;x*=0xc4ceb9fe1a85ec53ULL;x^=x>>33;return x;}
static uint64_t fnv(const uint8_t*p,int n,uint64_t h){for(int i=0;i<n;i++){h^=p[i];h*=0x100000001b3ULL;}return h;}
static uint8_t* slot(uint64_t k){ if(!k)k=1; uint64_t i=mix(k)&(HSIZE-1);
  while(keys[i] && keys[i]!=k) i=(i+1)&(HSIZE-1);
  if(!keys[i]) {keys[i]=k; vals[i]=0;} return &vals[i]; }
int main(){
  keys=calloc(HSIZE,8); vals=calloc(HSIZE,1); if(!keys||!vals){fprintf(stderr,"oom\n");return 1;}
  uint8_t gh[24]; if(fread(gh,1,24,stdin)!=24) return 1;
  uint32_t magic; memcpy(&magic,gh,4); int nsec = (magic==0xa1b23c4d);
  uint8_t buf[70000]; uint32_t ph[4]; rec_t r; uint64_t npk=0,nout=0,nfl=0;
  static char obuf[1<<20]; setvbuf(stdout,obuf,_IOFBF,sizeof obuf);
  while(fread(ph,4,4,stdin)==4){
    uint32_t cl=ph[2]; if(cl>sizeof buf) break; if(fread(buf,1,cl,stdin)!=cl) break; npk++;
    if(cl<34) continue; int off=12; uint16_t et=(buf[off]<<8)|buf[off+1]; off+=2;
    while((et==0x8100||et==0x88a8) && off+4<=(int)cl){ et=(buf[off+2]<<8)|buf[off+3]; off+=4; }
    uint8_t *ip=buf+off; int rem=cl-off; int ipver,l4off,proto; uint32_t ipl4len; uint8_t *sa,*da; int alen;
    if(et==0x0800){ if(rem<20) continue; ipver=4; int ihl=(ip[0]&15)*4; uint16_t tl=(ip[2]<<8)|ip[3];
      uint16_t fr=((ip[6]<<8)|ip[7]); if(fr&0x3fff) continue; proto=ip[9]; sa=ip+12; da=ip+16; alen=4;
      l4off=ihl; ipl4len=(tl>ihl)?tl-ihl:0; }
    else if(et==0x86dd){ if(rem<40) continue; ipver=6; proto=ip[6]; sa=ip+8; da=ip+24; alen=16;
      l4off=40; ipl4len=(ip[4]<<8)|ip[5]; }
    else continue;
    if(proto!=17 && proto!=6) continue; if(rem<l4off+14) continue;
    uint8_t *l4=ip+l4off; uint16_t sp=(l4[0]<<8)|l4[1], dp=(l4[2]<<8)|l4[3];
    int dir; if(dp==443 && sp!=443) dir=0; else if(sp==443 && dp!=443) dir=1; else continue;
    uint8_t *ca=dir?da:sa, *sv=dir?sa:da; uint16_t cp=dir?dp:sp;
    uint64_t h=0xcbf29ce484222325ULL; uint8_t pb=proto; h=fnv(&pb,1,h); h=fnv(ca,alen,h); h=fnv(sv,alen,h);
    uint8_t cpb[2]={cp>>8,cp&255}; h=fnv(cpb,2,h);
    int hl; uint8_t fl=0; uint32_t l4len; uint32_t seq=0;
    if(proto==17){ hl=8; l4len=ipl4len>=8?ipl4len-8:0; }
    else { if(rem<l4off+20) continue; hl=(l4[12]>>4)*4; fl=l4[13]; seq=((uint32_t)l4[4]<<24)|(l4[5]<<16)|(l4[6]<<8)|l4[7];
      l4len=ipl4len>(uint32_t)hl?ipl4len-hl:0; }
    int pcap_ = rem-l4off-hl; if(pcap_<0) pcap_=0; if(pcap_>56) pcap_=56; if((uint32_t)pcap_>l4len) pcap_=l4len;
    uint8_t *v=slot(h);
    if(*v==0xff) continue;
    if(*v==0){ nfl++;
      if(proto==17){ if(!(dir==0 && l4len>=1200 && pcap_>=1 && (l4[hl]&0x80))){*v=0xff;continue;} }
      else { if(!(dir==0 && (fl&0x02) && !(fl&0x10))){*v=0xff;continue;} }
      *v=1; }
    if(proto==17){ if(*v>UCAP) continue; (*v)++; }
    else { int syn=(fl&0x02)!=0; if(!syn){ if(l4len==0) continue; if(*v>12) continue; (*v)++; } }
    memset(&r,0,sizeof r);
    r.ts=ph[0]+ph[1]*(nsec?1e-9:1e-6); r.fkey=h; r.srv=0;
    if(alen==4){ r.srv=((uint64_t)sv[0]<<24)|(sv[1]<<16)|(sv[2]<<8)|sv[3]; }
    else { for(int i=0;i<8;i++) r.srv=(r.srv<<8)|sv[i]; }
    r.proto=proto; r.ipver=ipver; r.dir=dir; r.tflags=fl; r.l4len=l4len>65535?65535:l4len; r.ncap=pcap_; r.tseq=seq;
    memcpy(r.pl,l4+hl,pcap_); fwrite(&r,sizeof r,1,stdout); nout++;
  }
  fflush(stdout); fprintf(stderr,"packets=%llu new443flows=%llu records=%llu\n",
    (unsigned long long)npk,(unsigned long long)nfl,(unsigned long long)nout);
  return 0; }
"""


def build():
    if os.path.exists(BIN):
        return
    os.makedirs(os.path.dirname(BIN), exist_ok=True)
    src = BIN + ".c"
    with open(src, "w") as f:
        f.write(C_SRC)
    subprocess.check_call(["gcc", "-O2", "-o", BIN, src])


def extract(day, full=False):
    gz = os.path.join(BASE, f"{day}.pcap.gz")
    out_dir = os.path.join(BASE, "rec")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{day}_full.rec" if full else f"{day}.rec")
    t = time.time()
    cmd = f"gzip -dc {gz}" if full else f"head -c {PREFIX} {gz} | gzip -dc"
    with open(out, "wb") as fo:
        gzp = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        ex = subprocess.Popen([BIN], stdin=gzp.stdout, stdout=fo, stderr=subprocess.PIPE)
        gzp.stdout.close()
        err = ex.communicate()[1].decode()
        gzp.wait()
    print(day, err.strip(), f"{time.time() - t:.0f}s", os.path.getsize(out) // 2**20, "MiB", flush=True)


if __name__ == "__main__":
    build()
    full = "--full" in sys.argv[1:]
    for d in [x for x in sys.argv[1:] if x != "--full"]:
        extract(d, full)
