"""Finite-domain robust integer directions; descriptive sets, never CIs."""
from fractions import Fraction
import math

def affine(xs,ys):
    xbar,ybar=sum(xs)/len(xs),sum(ys)/len(ys)
    b=sum((x-xbar)*(y-ybar) for x,y in zip(xs,ys))/sum((x-xbar)**2 for x in xs)
    return ybar-b*xbar,b

def vertices(xs,ys,error):
    """All vertices of |a+b*x-y|<=error for a nondegenerate bounded design."""
    if len(xs)<2 or min(xs)==max(xs) or error<0:raise ValueError('invalid observed design')
    lines=[(x,y+sign*error) for x,y in zip(xs,ys) for sign in (-1,1)]
    result=[]
    for i,(x,y) in enumerate(lines):
        for x2,y2 in lines[i+1:]:
            if x2==x:continue
            b=(y2-y)/(x2-x);a=y-b*x
            if all(abs(a+b*t-v)<=error+1e-7 for t,v in zip(xs,ys)):
                if not any(abs(a-p[0])+abs(b-p[1])<1e-7 for p in result):result.append((a,b))
    if not result:raise ValueError('empty affine sensitivity set')
    return result

def fit_family(train,error_calibration,prefix_noise_ms=0):
    """Three fit points plus a separate error point; prospective point absent."""
    xs=[x['age'] for x in train];allpoints=train+[error_calibration]
    xall=[x['age'] for x in allpoints];sets={};point={};errors={}
    for key,label in [('K_ms','K'),('M_ms','M')]:
        a,b=affine(xs,[x[key] for x in train]);point[label]=dict(intercept=a,slope=b)
        # Independent error calibration expands a sensitivity set, not a PASS
        # claim. The never-read prospective observation tests this set later.
        error=max(prefix_noise_ms,1e-6,max(abs(a+b*x['age']-x[key]) for x in allpoints))
        sets[label]=vertices(xall,[x[key] for x in allpoints],error);errors[label]=error
    k,m=sets['K'],sets['M']
    return dict(point=point,error_radius_ms=errors,vertices=sets,
        b_low=min(x[1] for x in k),b_high=max(x[1] for x in k),
        c_low=min(x[0] for x in m)-max(x[0] for x in k),
        c_high=max(x[0] for x in m)-min(x[0] for x in k),
        d_low=min(x[1] for x in m),d_high=max(x[1] for x in m),
        age_min=min(xall),age_max=max(xall),interpretation='DESCRIPTIVE_SENSITIVITY_NOT_CI')

def direction(model,k):
    """Local average-cycle direction only when both adjacent candidates exist."""
    if type(k) is not int or not model['age_min']<=k or k+1>model['age_max']:
        return dict(action='UNCERTAIN',reason='ADJACENT_CANDIDATE_OUTSIDE_OBSERVED_DOMAIN')
    f=lambda x:Fraction(str(x))
    low,high=f(model['b_low'])*k*(k+1),f(model['b_high'])*k*(k+1)
    c0,c1=2*f(model['c_low']),2*f(model['c_high'])
    if model['c_low']>0 and high<c0:
        return dict(action='ECONOMIC_KEEP',reason='ROBUST_NEGATIVE_INTEGER_COST_DIFFERENCE',
            worst_margin_ms=float(c0-high)/(2*k*(k+1)))
    if model['b_low']>0 and model['c_low']>0 and low>=c1:
        return dict(action='ROBUST_ECONOMIC_PERIOD_DUE',reason='ROBUST_NONNEGATIVE_INTEGER_COST_DIFFERENCE',
            worst_margin_ms=float(low-c1)/(2*k*(k+1)))
    return dict(action='UNCERTAIN',reason='PARAMETER_SET_CHANGES_ECONOMIC_DIRECTION')
