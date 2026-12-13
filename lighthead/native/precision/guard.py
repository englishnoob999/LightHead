"""CPU specification of the experimental guard; not a proof of upstream Qrita."""
import math,struct

def fp32(x):return struct.unpack('f',struct.pack('f',x))[0]

def reference(values,k,p,cap=1024,logit_gap=.005,mass_gap=.0001,prob_gap=.00002):
    finite=[x for x in values if math.isfinite(x)]
    if any(math.isnan(x) or x==math.inf for x in values) or not k<len(finite)<=cap:return None
    s=sorted(finite,reverse=True);top=s[0];kth=s[k-1]
    if not (abs(top)<512 and abs(kth)<512 and kth-s[k]>logit_gap):return None
    r=k
    if p<1:
        w=[math.exp(x-top) for x in s[:k]];total=sum(w);target=p*total
        before=0.0
        for j,value in enumerate(w):
            after=before+value
            if after>=target:
                r=j+1;break
            before=after
        else:return None
        nxt=w[r] if r<k else 0.
        if not (target-before>mass_gap*total and after-target>mass_gap*total and s[r-1]-s[r]>logit_gap and w[r-1]-nxt>prob_gap*total):return None
    threshold=s[r-1]
    return [x if x>=threshold else -math.inf for x in values]
