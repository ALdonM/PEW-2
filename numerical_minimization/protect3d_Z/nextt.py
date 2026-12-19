"""part285 : pas suivant le long de vec0 par secante sur la pente relaxee.
usage : python nextt.py first m0.txt.json out.txt SLOPE FAC   (t = FAC*(-gu0)/SLOPE)
        python nextt.py next mprev.txt.json mcur.txt.json tprev out.txt FAC  (slope=(gu_cur-gu_prev)/tprev ; t = FAC*(-gu_cur)/slope)
t borne a [-8, 8]."""
import sys, json
m = sys.argv[1]
if m == "first":
    gu = json.load(open(sys.argv[2]))["gu"]; slope = float(sys.argv[4]); fac = float(sys.argv[5]); out = sys.argv[3]
else:
    gp = json.load(open(sys.argv[2]))["gu"]; gc = json.load(open(sys.argv[3]))["gu"]; tp = float(sys.argv[4]); out = sys.argv[5]; fac = float(sys.argv[6])
    slope = (gc - gp) / tp; gu = gc
    if not slope > 1e-7: slope = 3.5e-6
t = max(-8.0, min(8.0, fac * (-gu) / slope))
print("gu=%.4e slope=%.4e t=%.4f" % (gu, slope, t), flush=True)
open(out, "w").write("%.8f\n" % t)
json.dump(dict(gu=gu, slope=slope, t=t), open(out + ".json", "w"))
