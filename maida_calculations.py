"""Pure scenario calculations extracted from MAIDA. Synthetic planning assumptions."""
import numpy as np

def allocate_shared_hours(demand_mh, available_techs, hours_per_technician):
    available_capacity=float(available_techs)*hours_per_technician
    remaining_capacity=available_capacity
    allocations=[]
    for mh in demand_mh:
        allocated=min(float(mh),remaining_capacity)
        allocations.append(allocated)
        remaining_capacity-=allocated
    return available_capacity, allocations

def additional_technicians_required(uncovered_exact, hours_per_technician):
    return int(np.ceil(max(0,uncovered_exact-1e-9)/hours_per_technician))

def staffing_scenario(demand_mh, total_demand, available_techs, extra_techs, hours_per_technician, reserve_cost, expedite_cost):
    capacity=(available_techs+extra_techs)*hours_per_technician
    remaining=capacity
    gaps=[]
    for mh in demand_mh:
        used=min(float(mh),remaining)
        remaining-=used
        gaps.append(max(0,float(mh)-used))
    priority=sum(g>0.05 for g in gaps)
    return {'Additional technicians':extra_techs,'Capacity coverage (%)':round(100*min(capacity,total_demand)/total_demand,1) if total_demand else 100.0,'Uncovered MH':round(sum(gaps),1),'ATA needing review':priority,'Estimated cost (USD)':extra_techs*reserve_cost+priority*expedite_cost}

def capacity_tat_scenario(label, techs, daily_mh, tat_window, effective_demand, tat_daily_cost):
    per_day=float(techs)*daily_mh
    window_capacity=per_day*tat_window
    outstanding=max(0.0,effective_demand-window_capacity)
    if outstanding<1e-8:
        days=0
        status='Covered in assumed window'
        exposure=0.0
    elif per_day<=0:
        days=None
        status='No daily capacity: duration undefined'
        exposure=None
    else:
        days=int(np.ceil(outstanding/per_day-1e-10))
        status='Beyond assumed window'
        exposure=days*tat_daily_cost
    return {'Scenario':label,'Daily technicians':int(techs),'Daily capacity (MH)':round(per_day,1),'Window capacity (MH)':round(window_capacity,1),'Residual MH':round(outstanding,1),'Illustrative extra days':days,'Hypothetical delay exposure (USD)':exposure,'Status':status}
