"""One finite hybrid assessment. Preserve old campaigns and enforce the user's ten-GPU budget."""
import json,os,sys,hashlib,time,fcntl,re,datetime
from pathlib import Path
from confirm_watch import stamp,read,atomic,shell,queue
from g1_start import D,allowed
# Keep the final two hours before the competition deadline clear for delivery.
LIMIT=datetime.datetime(2026,12,30,3,0,tzinfo=datetime.timezone.utc).timestamp()  # engineering buffer moved 10:00->11:00 SGT at user request for reserved r08 panel 105755/105762; challenge deadline 12:00 SGT (value is in UTC)
H=Path('out/recheck/hybrid')
E=H.parent/'evening'
def alive():
    return allowed(H,until=LIMIT) and not (E/'STOP').exists()
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
from hybrid_budget import available
def plan_for(key):
    def examples(pairs):
        return [dict(read(E/source/'plan.json')[i],steps=steps) for source,i,steps in pairs]
    if key=='whole-compliance':
        rows=plan_for('whole-origin')
        early=(8365,591,7458,331,9666,1393,5532,4314)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,opening_damping=True) for r in rows]
    if key=='whole-origin':
        # Same controller for all starts. Schedule recent alignment failures
        # and prior clearances early to check both recoveries and regressions.
        rows=plan_for('whole-restraint')
        early=(7458,9350,5759,3869,331,5213,8365,9061)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,calibrated_retry=True) for r in rows]
    if key=='whole-tangent':
        return [dict(r,wall_pivot=True) for r in plan_for('whole-shear')]
    if key=='whole-restraint':
        # The five prior unnecessary stops and a full-score check run first.
        # Every participant gets the same configuration and limits.
        rows=plan_for('whole-sensing')
        early=(5213,7458,4314,5532,9350,3010)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,final_support=True) for r in rows]
    if key=='whole-shear':
        rows=plan_for('whole-cleaning')
        early=(4150,1495,5532,8365,7745,331,9350,3869)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,shear_check=True) for r in rows]
    if key=='whole-focus':
        return [dict(r,focus_lid=True) for r in plan_for('whole-cleaning')]
    if key=='whole-envelope':
        rows=plan_for('whole-supported')
        early=(7745,7272,5213,1393,8365,5759,9061,7458)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,placement_envelope=True) for r in rows]
    if key=='whole-supported':
        rows=plan_for('whole-cleaning')
        # These starts previously exposed opposite responses at the far
        # wall. The ordering is only used by the evaluator.
        early=(9874,5213,7272,9350,331,8365,3869,1393)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,supported_clearance=True) for r in rows]
    if key=='whole-descent':
        rows=plan_for('whole-touch')
        early=(7272,331,7745,4314,7458,1393,8365,5213,5532,3010)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,expert_descent=True) for r in rows]
    if key=='whole-touch':
        rows=plan_for('whole-recontact')
        early=(1393,3869,7272,5213,591,9874,9350,7745,4150,1495)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,touch_feedback=True,retry_after_pressure=True) for r in rows]
    if key=='whole-recontact':
        # Same policy for every start. Prioritize states with archived weak
        # contact for the comparison. The participant never sees this order.
        rows=plan_for('whole-cleaning')
        early=(9874,7272,5213,591,4150,1495,3869,1393,2725,9350)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,calibrated_retry=True) for r in rows]
    if key=='whole-cleaning':
        rows=plan_for('whole-preshape')
        return [dict(r,glide=True,withdraw_progress=True) for r in rows]
    if key=='whole-landing':
        rows=plan_for('whole-verified')
        early=(3869,1393,5213,7458,591,5759,8365,7272,4314,9061)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,landing=True) for r in rows]
    if key=='whole-preshape':
        rows=plan_for('whole-verified')
        early=(4150,7272,9874,331,3869,8365,7745,5213,591,1495)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,preshape=True) for r in rows]
    if key=='whole-glide':
        rows=plan_for('whole-verified')
        early=(9874,5213,7272,2725,4150,9350,1495,3869)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,glide=True) for r in rows]
    if key=='whole-grip':
        rows=plan_for('whole-verified')
        early=(331,4150,8365,7745,5532,1495,7272,591)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,grip_alignment=True) for r in rows]
    if key=='whole-shift':
        # This comparison isolates the frozen actor's only action on the lead.
        rows=plan_for('whole-verified')
        return [dict(r,shift_approach=True) for r in rows]
    if key=='whole-mount':
        rows=plan_for('whole-transit')
        early=(9061,7745,5759,7272,5213,8365,4150,591,3010,7458)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,soft_mount=True) for r in rows]
    if key=='whole-transit':
        # Evaluate the same fixed participant with clearance, transfer and
        # post-release checks. The order only affects when results arrive.
        rows=plan_for('whole-feedback')
        early=(331,3869,9350,7745,3010,9061,9874,7272,5213,1393)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,settle_entry=True,withdraw_progress=True,post_release=True) for r in rows]
    if key=='whole-feedback':
        rows=plan_for('whole-verified')
        # Scheduling order only. No scene information goes into either correction.
        early=(331,3869,7272,591,5213,9874,4150,2725,1393,9061)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,free_roll=True,calibrated_retry=True) for r in rows]
    if key=='whole-release':
        rows=plan_for('whole-verified')
        # Prioritize previous clearance, heading and installation stalls.
        early=(8365,9874,7745,7458,3010,9061,1393,2725)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,post_release=True) for r in rows]
    if key=='whole-pressure':
        rows=plan_for('whole-verified')
        early=(2725,591,7272,1393,5213,9350,3869,331)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,retry_after_pressure=True) for r in rows]
    if key=='whole-pivot':
        # Same activation as the unloaded clearance trial. Only the
        # free-space test for a stationary vertical offset has changed.
        return plan_for('whole-clearance')
    if key=='whole-clearance':
        rows=plan_for('whole-verified')
        # Check both recent alerts and successful controls before the rest.
        early=(331,7272,591,4150,7745,1393,4314,9350)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,finger_clearance=True) for r in rows]
    if key=='whole-contact':
        rows=plan_for('whole-carry')
        early=(591,9666,9061,7458,5213,9874,1393,2725)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,settle_retry=True,verify_unload=True) for r in rows]
    if key=='whole-carry':
        # Keep the leading early and late policy fixed. Recheck obstruction
        # after release and geometrically stalled sponge transfers only.
        rows=plan_for('whole-verified')
        early=(1495,2725,4314,331,5759,5213,591)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,inward_reach=True,withdraw_progress=True,seat_rebound=True) for r in rows]
    if key=='whole-align':
        rows=plan_for('whole-slide')
        early=(5213,9874,9061,591,7272,1393)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,settle_retry=True) for r in rows]
    if key=='whole-slide':
        rows=plan_for('whole-intent')
        early=(1495,4150,331,8365,5213,9874,591)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,review_slide=True) for r in rows]
    if key=='whole-intent':
        rows=plan_for('whole-soft')
        early=(4150,9350,1495,331,5213,7458)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,release_guard='intent') for r in rows]
    if key=='whole-soft':
        rows=plan_for('whole-motion')
        early=(9350,7272,3869,9874,5213,1393,4150,8365)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,wallctl='soft_load')for r in rows]
    if key=='whole-motion':
        rows=plan_for('whole-verified')
        # Prioritize early moving holds for inspection. Do not change the
        # policy, time allocation or evaluation set by starting position.
        early=(5213,9874,1495,4314,7458,9350)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,wallctl='motion')for r in rows]
    if key=='whole-verified':
        # Earlier alerts and independent closure stalls first, then the rest
        # of the original development list. Every row has the same policy.
        rows=plan_for('whole-support')
        early=(4314,7458,5213,9061,7745,591,2725,1393,9350)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,wallctl='verified',release_guard='unwind')for r in rows]
    if key=='whole-support':
        # Schedule previously difficult starts first for diagnostics. All 20
        # starts get one identical participant profile, with no scene input.
        rows=plan_for('whole-sensing')
        early=(5213,9350,1393,591,4150,8365)
        rows.sort(key=lambda r:early.index(r['scene']) if r['scene'] in early else len(early))
        return [dict(r,wallctl='supported',release_guard='probe_clear') for r in rows]
    if key in ('whole-sensing','whole-stroke'):
        # Keep the order, scenes and action budget of the coordinated reference.
        # Every row has exactly the same runtime settings.
        rows=plan_for('whole-system')
        if key=='whole-stroke':return [dict(r,early_descent=True) for r in rows]
        return [dict(r,early_descent=True,wallctl='repress',surface_checks=True,
                     release_guard='clear',wrist_response=True)for r in rows]
    if key=='unwind-pairs':
        import random
        order=random.Random(91462)
        base=plan_for('whole-system')[0]
        rows=[]
        # Six separate stalls, one repeat of the common stall, one control.
        for i,scene in enumerate((9061,7745,591,5213,2725,7458,9061,3010)):
            first=order.getrandbits(1)
            for arm in (first,1-first):
                rows.append(dict(base,scene=scene,probe_pair=i,probe_arm=arm,
                    development_group='relief_pilot',release_guard='unwind_only' if arm else 'both'))
        return rows
    if key=='fixture-pairs':
        import random
        order=random.Random(54684)
        base=plan_for('whole-system')[0]
        rows=[]
        # Three repeats apiece of the two previously affected poses. Two
        # separate regression checks. No independent significance claim.
        for j,scene in enumerate((9350,1495,9350,1495,3010,9350,1495,9666)):
            first=order.getrandbits(1)
            for arm in (first,1-first):
                rows.append(dict(base,scene=scene,probe_pair=j,probe_arm=arm,
                    development_group='fixture_pilot',release_guard='probe' if arm else 'both'))
        return rows
    if key=='wrist-level':
        # Same assigned profile and blind wrist sensor. Add vertical alignment
        # between the completely unloaded withdrawal and a second approach.
        import random
        order=random.Random(118760)
        base=plan_for('whole-system')[0]
        cases=[]
        for j,scene in enumerate((591,9350,3869,9874,7458,5213,2725,9666)):
            first=order.getrandbits(1)
            for arm in (first,1-first):
                cases.append(dict(base,scene=scene,probe_pair=j,probe_arm=arm,
                    development_group='shaft_pilot',wrist_response=bool(arm)))
        return cases
    if key=='wrist-load':
        import random
        # Six low-response starts, one false alert in an earlier variant,
        # one high-response successful control. No scene input to the agent.
        base=plan_for('whole-system')[0]
        order=random.Random(103507)
        pairs=[]
        for j,scene in enumerate((9874,7458,7272,5759,2725,9350,8365,1495)):
            first=order.getrandbits(1)
            for arm in (first,1-first):
                pairs.append(dict(base,scene=scene,probe_pair=j,probe_arm=arm,
                         development_group='shaft_pilot',wrist_response=bool(arm)))
        return pairs
    if key=='recheck-pairs':
        import random
        order=random.Random(129152)
        base=plan_for('whole-system')[0]
        rows=[]
        # Development only. Include prior floor slip, wall slip, difficult
        # withdrawals and successful episodes as regression controls.
        for j,scene in enumerate((9350,8365,7745,9061,4150,7272,4314,591)):
            first=order.getrandbits(1)
            for arm in (first,1-first):
                rows.append(dict(base,scene=scene,probe_pair=j,probe_arm=arm,
                    development_group='recovery_pilot',surface_checks=bool(arm),
                    wallctl='repress' if arm else base['wallctl'],
                    release_guard='clear' if arm else base['release_guard']))
        return rows
    if key=='finger-sense':
        import random
        order=random.Random(530281)
        pairs=[]
        base=plan_for('whole-system')[0]
        for j,scene in enumerate((9874,7458,7272,2725,3869,591,9666,5213)):
            a=order.getrandbits(1)
            for arm in (a,1-a):
                pairs.append(dict(base,scene=scene,development_group='finger_pilot',
                     probe_pair=j,probe_arm=arm,check_fingers=bool(arm)))
        return pairs
    if key=='demo-down':
        import random
        order=random.Random(228324)
        seeds=(7458,9874,9061,1495,5213,1393,3869,7745)
        # Same fixed participant for each scene. Only the downward allowance changes.
        plain=plan_for('whole-system')[0]
        pairs=[]
        for j,scene in enumerate(seeds):
            a=order.getrandbits(1)
            for arm in (a,1-a):
                pairs.append(dict(plain,scene=scene,development_group='vertical_pilot',
                        probe_pair=j,probe_arm=arm,demo_descent=bool(arm)))
        return pairs
    if key=='rl-wall-eval':
        from feedback_contact_freeze import validation
        return validation(plan_for('whole-system')[0])
    if key in ('rl-wall-a','rl-wall-b'):
        file=H.parent/'contact-learning/registered.json'
        assert digest(file)=='a91f55b93479fc8bd38abd5f1d29debdd0bbc91c3ab83cca4835cc871f9ad1de'
        rows=read(file)['training']
        subset=rows[:24] if key=='rl-wall-a'else rows[24:]
        assert len(subset)==24 and len(set(x['start']for x in subset))==12
        # Every reset receives each action, assigned before the first observation.
        source=plan_for('whole-system')[0]
        return [dict(source,scene=v['start'],wallctl='pressure_window',
                development_group='randomized_training',steps=6500,
                learn_draw=v['arm'],learn_pair=v['pair'])for v in subset]
    if key in ('early-seat','guarded-wall','whole-feedback','guarded-trial'):
        targets={'early-seat':(7745,4150,3869,9666,4314,9874),
                 'guarded-wall':(9061,5213,1393,7458,9874,4150),
                 'guarded-trial':(7745,9061,5213,1393,4150,8365,7458,9666)}
        order=targets.get(key,targets['guarded-trial'])
        rows=sorted(plan_for('whole-system'),key=lambda r:order.index(r['scene'])
                    if r['scene'] in order else len(order))
        if key!='whole-feedback':rows=[r for r in rows if r['scene'] in order]
        if key=='early-seat':return [dict(r,release_guard='early') for r in rows]
        if key=='guarded-wall':return [dict(r,wallctl='pressure_window') for r in rows]
        return [dict(r,release_guard='early',wallctl='responsive',late_verification=True,
                     positive_entry=True) for r in rows]
    if key in ('whole-review','wrist-review'):
        targets=(8365,1495,3010,7458,4314,591)
        rows=sorted(plan_for('whole-system'),key=lambda r:targets.index(r['scene'])
                    if r['scene'] in targets else len(targets))
        return [dict(r,late_verification=True,positive_entry=True)
                for r in rows if key=='whole-review' or r['scene'] in targets]
    if key in ('slide-press','slide-travel'):
        priority=(4150,7745,5532,8365,5213,4314)
        source={r['scene']:r for r in plan_for('whole-system')}
        wall='repress' if key=='slide-press' else 'travel_retry'
        return [dict(source[i],wallctl=wall) for i in priority]
    if key=='travel-press':
        # Match one fixed participant profile. Intervention only on the
        # loaded free approach to Y+, before reaching the pressure region.
        priority=(9061,5213,4150,7272,9874,8365,4314,591)
        source={r['scene']:r for r in plan_for('whole-system')}
        return [dict(source[i],wallctl='travel') for i in priority]
    if key=='whole-system':
        priority=(1495,3010,4150,5213,7458,7745,1393)
        rows=sorted(plan_for('whole-reach'),key=lambda r:priority.index(r['scene'])
                    if r['scene'] in priority else len(priority))
        return [dict(r,wallctl='coordinated') for r in rows]
    if key in ('whole-margin','whole-center','whole-balance','whole-reach'):
        # No scene-based control. Each participant profile is held fixed
        # across the complete registered development panel.
        wall='balance' if key=='whole-reach' else key.split('-')[1]
        return [dict(r,wallctl=wall,reach_forecast=key=='whole-reach',transport_forecast=key=='whole-reach',verify_again=True,release_guard='both',brake_margin=True)
                for r in plan_for('whole-client')]
    if key=='whole-client':
        priority=(4150,5213,4314,3869,7458,7745)
        rows=sorted(plan_for('whole-a'),key=lambda r:priority.index(r['scene'])
                    if r['scene'] in priority else len(priority))
        assert sorted(r['scene']for r in rows)==sorted(
            t['scene']for letter in 'abcd' for t in plan_for('panel20-lock'+letter))
        return [dict(s,interface='participant') for s in rows]
    if key in ('release-both','release-pressure','release-rebound'):
        opts={'release-both':(7458,4150,9874,9666,591,4314,6361),
              'release-pressure':(7458,9061,4150,4314),'release-rebound':(9874,6361,9666,4314)}
        return [dict(plan_for('whole-a')[0],scene=i,release_guard=key.split('-')[1],
                     wallctl='margin' if i==4150 else ('reserve' if i==9061 else 'withdraw'),
                     development_group='release_check')for i in opts[key]]
    if key in ('shift-center','shift-balance'):
        group={'shift-center':(5213,9061,9874,5759,7458,4314,4150),
               'shift-balance':(8365,7272,5213,9061,9874,5759,4314,4150,3869)}
        return [dict(plan_for('whole-a')[0],scene=i,wallctl=key.split('-')[1],
                     development_group='tangent') for i in group[key]]
    if key=='pad-pivot':
        return [dict(plan_for('whole-a')[0],scene=i,wallctl='pivot',development_group='grip_angle')
                  for i in (4150,7745,5532,1393,5213,331,3869,4314)]
    if key=='reserve-margin':
        return [dict(plan_for('whole-a')[0],scene=i,wallctl='margin',development_group='load_margin')
                 for i in (4150,7745,5213,3869,331,9061,4314,7458)]
    if key=='view-recovery':
        return [dict(plan_for('whole-a')[0],scene=i,verify_again=True,reach_forecast=True,
                     transport_forecast=True,development_group='visual_recheck')
                for i in (1495,3010,4314)]
    if key=='close-approach':
        return [dict(plan_for('whole-a')[0],scene=i,brake_margin=True,
                     wallctl='floor',development_group='side_approach')
                 for i in (1393,3869,591,4314)]
    if key in ('look-transport','look-both'):
        return [dict(plan_for('whole-a')[0],scene=i,reach_forecast=key=='look-both',
                     transport_forecast=True,development_group='arm_range')
                 for i in (3010,1495,8365,5759,4150,5532,4314)]
    if key in ('reach-forecast','reach-plain'):
        return [dict(plan_for('whole-a')[0],scene=i,reach_forecast=key.endswith('forecast'),
                 development_group='range_test')for i in (8365,1495,4150,5532,4314)]
    if key in ('wall-pad','wall-sense','wall-combine'):
        targets={'wall-pad':(4150,5213,9061,331,3869,4314),
                 'wall-sense':(2725,6361,1217,3869,9666,4314),
                 'wall-combine':(4150,5213,3869,2725,6361,9061,3541,4314)}
        return [dict(plan_for('whole-a')[0],scene=i,wallctl=key.split('-')[1],
                     development_group='pressure_alignment')for i in targets[key]]
    if key in ('wall-reserve','wall-control'):
        return [dict(plan_for('whole-a')[0],scene=i,wallctl='reserve' if key=='wall-reserve' else 'withdraw',
                     development_group='far_reserve')for i in (4150,9061,5213,6361,3541,1217)]
    if key in ('floor-repeat','floor-original'):
        cases={r['scene']:r for r in plan_for('whole-a')}
        return [dict(cases[i],wallctl='floor' if key=='floor-repeat' else 'withdraw',
                     development_group='floor_response') for i in (3869,7272,9874,5213,1393,591)]
    if key=='whole-a':
        # One fixed candidate, every registered start, no removals.
        src=plan_for('panel-reference')[4:24]
        assert len(set(s['scene'] for s in src))==20
        common=plan_for('finish-clear')[0]
        return [dict(common,scene=s['scene'],replicate=0,development_group='integrated',
                     wallctl='withdraw',turn='align_track',park='stance',approach_planner='pocket',
                     hand_guard=True,verify_trend=True)for s in src]
    if key=='clear-hand':
        return [dict(plan_for('finish-clear')[0],scene=s,hand_guard=True,development_group='hinge')
                for s in (4314,5759,7458,9666,3541,6361)]
    if key in ('ik-grasp','ik-deep','ik-center','ik-place','ik-pocket'):
        return [dict(plan_for('finish-repeat')[0],scene=cfg['scene'],approach_planner=key.split('-')[1],
                     development_group='grasp_ik')for cfg in plan_for('carry-reach')]
    if key=='wall-withdraw':
        return [dict(s,wallctl='withdraw',development_group='clearance')for s in plan_for('wall-relief')]
    if key=='wall-egress':
        row=plan_for('wall-relief')[0]
        return [dict(row,wallctl='egress',scene=s,development_group='exit')
                for s in (6361,4314,3541,9666,1217,5213)]
    if key in ('wall-relief','wall-bridge'):
        return [dict(s,wallctl=key.split('-')[1],development_group='unload')
                for s in sorted(plan_for('wall-protected'),key=lambda s:s['scene']!=5213)]
    if key in ('wall-support','wall-dwell','wall-both'):
        return [dict(cfg,wallctl=key.split('-')[1],development_group='contact')
                for cfg in plan_for('wall-protected')]
    if key in ('wall-edge','wall-incline','wall-protected'):
        # Same held-out diagnostics and policy RNG. Return to the trained
        # quantile for discrete turns, pivot the held pad about its center.
        cfg=plan_for('finish-track')[0]
        return [dict(cfg,scene=i,wallctl='edge' if key=='wall-edge' else 'incline',
                 park='stance' if key=='wall-protected' else False,development_group='near_pressure')
                for i in (1217,5213,3541,6361,9666,4314)]
    if key in ('pad-stance','pad-advance'):
        cfg=plan_for('finish-track')[0]
        return [dict(cfg,scene=i,park=key.split('-')[1],development_group='stance')
                for i in (1217,5213,591,7272,9874,3541)]
    if key in ('carry-reach','carry-reserve','carry-brake','carry-swing','carry-cruise','carry-steer'):
        cfg=plan_for('finish-repeat')[0]
        frozen=[s for suffix in 'abcd' for s in plan_for('panel20-lock'+suffix)]
        cases=[next(s for s in frozen if s['scene']==scene) for scene in [4150,7745,5532,1495,8365,4314]]
        return [dict(cfg,turn=key.split('-')[1],scene=c['scene'],development_group='reach')
                for c in cases]
    if key in ('world-jaw','world-shaft','world-load','world-depth'):
        cases=plan_for('finish-track')
        return [dict(c,turn=key.replace('-','_'),development_group='chamber') for c in cases]
    if key in ('finish-margin','finish-clear'):
        cfg=plan_for('finish-repeat')[0]
        targets=[plan_for('panel-reference')[4],plan_for('finish-fast')[1],plan_for('finish-fast')[0],plan_for('finish-fast')[3]]
        return [dict(cfg,scene=t['scene'],return_margin=True,development_group='return',
                     insertion='reactive' if key=='finish-clear' else 'momentum')for t in targets]
    if key in ('finish-align','finish-track'):
        turns='align_track' if key=='finish-track' else 'align_early'
        cfg=plan_for('finish-repeat')[0]
        # Matched independent tests put two recurring misses first.
        starts=[plan_for('finish-fast')[2], plan_for('panel-reference')[5],
                plan_for('finish-fast')[0], plan_for('finish-fast')[1],plan_for('finish-fast')[3]]
        return [dict(cfg,turn=turns,scene=c['scene'],development_group='aim')for c in starts]
    if key=='client-final':
        fixed=plan_for('finish-repeat')[0]
        return [dict(fixed,scene=z['scene'],development_group='client',interface='participant') for z in plan_for('finish-fast')]
    if key.startswith('panel20-lock') or key=='finish-repeat':
        # The successful candidate owns all of its controls. Only reset
        # identifiers, reporting metadata and the inference seed may change.
        win=H/'finish-fast'
        assert digest(win/'sources.json')=='3474b62dbf951be70b5c289f1500c9a67f80f054b3744634fa5751f724a9243a'
        base=read(win/'source'/win/'plan.json')[0]
        assert base['scene']==3541 and base['rng']==3982
        if key=='finish-repeat':
            return [dict(base,replicate=i+1,development_group='repeat')for i in range(3)]
        assert key[-1] in 'abcd'
        group='abcd'.index(key[-1])
        return [dict(base,scene=c['scene'],replicate=0,development_group='comparison')
                for c in plan_for('panel-reference')[4+group:24:4]]
    if key in ('panel20-pose','panel20-fast','panel20-adaptive','panel20-flexible','panel20-reactive'):
        row=plan_for('finish-'+key.split('-')[1])[0]
        return [dict(row,**{k:t[k] for k in ('scene','rng','replicate','development_group')})
                for t in plan_for('panel-reference')[4:24]]
    if key in ('finish-flexible','finish-reactive'):
        return [dict(s,feedback=key,insertion=key.split('-')[1]) for s in plan_for('finish-pose')]
    if key in ('finish-pose','finish-fast','finish-gentle','finish-adaptive'):
        source={'finish-gentle':'lift-gentle','finish-adaptive':'lift-adaptive'}.get(key,'lift-pose')
        return [dict(s,feedback=key,insertion='momentum' if key=='finish-fast' else 'coupled')
                for s in plan_for(source)]
    if key in ('relief-pose','relief-vote','relief-gentle'):
        src='lift-gentle' if key=='relief-gentle' else 'lift-pose'
        return [dict(s,feedback=key,insertion='consensus' if key=='relief-vote' else 'unload') for s in plan_for(src)]
    if key in ('mix-vote','mix-flat','mix-safe'):
        mode='flat' if key=='mix-flat' else 'consensus'
        return [dict(r,insertion=mode,feedback=key)for r in
                plan_for('mix-curve' if key=='mix-safe' else 'mix-adaptive')]
    if key in ('mix-edge','mix-incline','mix-adaptive'):
        mode='incline' if key=='mix-incline' else 'edge'
        return [dict(c,feedback=key,wallctl=mode,lift_mode='pose' if key=='mix-adaptive' else None)
                for c in plan_for('mix-route')]
    if key.startswith('lift-'):
        v=key[5:]
        assert v in ('pose','height','adaptive','gentle','limited','hold')
        examples=plan_for('mix-route')
        # Same start matrix and policy for every ablation. Only the lift changes.
        cases=([examples[1]]+[dict(examples[0],scene=plan_for('dock-full')[16]['scene'],
                        rng=plan_for('dock-full')[16]['rng'],development_group='targeted')]
               +[examples[0],examples[3]])
        return [dict(r,lift_mode=None if v=='hold' else v,feedback=key) for r in cases]
    if key in ('mix-route','mix-level','mix-mount','mix-return'):
        style={'mix-route':'balance','mix-level':'level','mix-mount':'mount','mix-return':None}[key]
        # Paired training diagnostics use a separate launcher. All jobs here
        # begin at reset and have no access to the saved control history.
        return [dict(r,insertion=style,feedback=key) for r in plan_for('mix-curve')]
    if key in ('mix-ring','mix-curve','mix-clean','mix-bend','mix-disks'):
        source={'mix-ring':'mix-map','mix-curve':'mix-map','mix-clean':'mix-calibrated',
                'mix-bend':'mix-calibrated','mix-disks':'mix-memory'}[key]
        wipe='corridor' if key in ('mix-curve','mix-bend','mix-disks') else 'retain'
        return [dict(row,feedback=key,wallctl=wipe,ring=True) for row in plan_for(source)]
    if key in ('join-contact','join-press'):
        # Targeted repeat of earlier successful acquisitions. Do not use
        # this set as an estimate over random positions.
        bases=[('panel-release',25),('dock-full',16),('approach',8),('gain-both',8),('gain-lid',1)]
        return [dict(plan_for(k)[i],wallctl='retain' if key=='join-contact' else 'steady',
                     targeted_pair=[k,i]) for k,i in bases]
    if key in ('mix-combined','mix-retain','mix-steady'):
        return [dict(r,feedback=key,wallctl=key[4:])for r in plan_for('mix-map')]
    if key in ('mix-swing','mix-flex','mix-map','mix-bank','mix-axis'):
        return [dict(r,feedback=key,wallctl='flex' if key=='mix-flex' else 'swing',
                     map_tray=key in ('mix-map','mix-axis','mix-bank'),
                     primary_map=key in ('mix-axis','mix-bank')) for r in plan_for('mix-calibrated')]
    if key in ('mix-memory','mix-calibrated','mix-tight','mix-wide'):
        return [dict(r,feedback=key,object_frame=0.,memory=key[4:])
                for r in plan_for('mix-part')]
    if key in ('mix-part','mix-half','mix-base','mix-median','mix-zero'):
        # Matched with field-left. First four design cases, then the same
        # four comparison positions. The trajectories and checks use no IDs.
        a={'mix-zero':0.,'mix-part':.80,'mix-half':.45,'mix-median':.8,'mix-base':.80}[key]
        return [dict(r,feedback=key,object_frame=a,corroborate=True,
                     support=36 if key=='mix-median' else 16,
                     wallctl='tilt',dock='full' if key=='mix-base' else None)
                for r in plan_for('field-left')]
    if key in ('point-part','point-ctrl','point-half'):
        # Prior failed and successful releases. These starts are for debugging,
        # not a random estimate of success across new positions.
        cases=[('center',28),('ring',27),('reference',31),('ring',1),
               ('reference',5),('center',25),('ring',30),('ring',2),
               ('center',32),('center',33),('reference',24),('ring',8)]
        return [dict(plan_for('panel-'+tag)[i],feedback=key,seating=True,corroborate=True,
               paired=[tag,i],object_frame={'point-part':.80,'point-ctrl':0.,'point-half':.45}[key],
               wallctl='reach') for tag,i in cases]
    if key in ('field-left','field-side','field-deep','field-wide','field-mix','field-dock'):
        mode={'field-left':0,'field-side':3,'field-wide':2,'field-deep':1,'field-mix':0,'field-dock':0}[key]
        rows=plan_for('panel-reference')
        return [dict(rows[i],feedback=key,field=mode,support=16,blend=.20 if key=='field-mix' else 0.,
                     dock='full' if key=='field-dock' else None,seating=True,wallctl='reach')
                for i in (0,1,2,3,10,14,4,5)]
    if key in ('seat-vote','seat-guard','seat-pair','seat-next'):
        # Prior missed visual confirmations and positive controls. Analyze as targeted starts.
        cases=[('reference',5),('release',29),('release',25),('reference',27),('ring',7),('release',23),
               ('reference',24),('center',12),('center',15),('reference',45),('ring',8),('release',20)]
        return [dict(plan_for('panel-'+tag)[i],feedback=key,seating=key not in ('seat-pair',),
               paired=[tag,i],wallctl='adaptive' if key in ('seat-next','seat-pair') else None,
               recover=key=='seat-guard') for tag,i in cases]
    if key in ('course','line','approach','course-repeat','line-repeat','approach-repeat'):
        # Same 20 untuned starts and seeds as the existing comparison runs.
        base=plan_for('dock-repeat' if key.endswith('-repeat') else 'dock-full')
        return [dict(row,dock=None,rail=key.split('-')[0],feedback=key) for row in base]
    if key in ('gain-lid','gain-hand','gain-both','gain-control'):
        # Targeted prior misses, two challenge cases that cannot reacquire in
        # the offline audit, plus positive controls. This is NOT a random panel.
        targets=[('release',20),('center',29),('release',11),('center',15),('release',19),('center',43),
                 ('release',17),('reference',17),('center',17),('release',13),('release',25),('reference',5)]
        return [dict(plan_for('panel-'+tag)[i],feedback=key,paired=[tag,i],
                     recover=key in ('gain-lid','gain-both'),reach=key in ('gain-hand','gain-both'))
                for tag,i in targets]
    if key in ('dock-check','dock-full','dock-yaw','dock-repeat'):
        # Matched development cases and seeds, preserving the unaligned reference.
        rows=plan_for('panel-reference')
        order=[10,14,4,5,6,7,8,9,11,12,13,15,16,17,18,19,20,21,22,23]
        if key=='dock-check':order=order[:1]
        elif key=='dock-repeat':order=[i+24 for i in order]
        return [dict(rows[i],dock='yaw' if key=='dock-yaw' else 'full') for i in order]
    if key in ('panel-reference','panel-center','panel-ring','panel-release'):
        # One fixed matrix only. First four cases are design anchors. Use
        # the 20 previously registered development starts for comparisons.
        p=Path('out/recheck/g1/scenes/development.json')
        assert digest(p)=='c04684a95faeb2b1bf3eeaf7b4c88955d8e7689e07e310686e626f628a35d01b'
        starts=[1217,3541,7621,6361]+read(p)['scenes']
        assert len(starts)==len(set(starts))==24
        base=plan_for('free')[0]
        return [dict(base,scene=scene,rng=3981+i+rep*1000,replicate=rep,
                development_group='design' if i<4 else 'comparison',
                center=key!='panel-reference',park=False,late=True,turn='roll_early',
                ring=key in ('panel-ring','panel-release'),drop='nudge' if key=='panel-release' else None,
                steps=12500)
                for rep in range(2) for i,scene in enumerate(starts)]
    if key.endswith(('-0','-1','-2','-3')):
        return [plan_for(key[:-2])[int(key[-1])]]
    if key in ('free','freedev','freeplus','freeplusdev'):
        return [dict(s,park=False) for s in plan_for(key.replace('free','confirm',1))]
    if key in ('confirm','confirmdev','confirmplus','confirmplusdev'):
        basis='centerplus' if 'plus' in key else 'center'
        return [dict(s,sponge='confirm') for s in plan_for(basis+('dev' if key.endswith('dev') else ''))]
    if key in ('center','centerdev','centerplus','centerplusdev','centerorig','centerorigdev'):
        basis='park' if key.startswith('centerorig') else 'parkearly'
        base=basis+('dev' if key.endswith('dev') else '')
        return [dict(s,center=True,drop='nudge' if key.startswith('centerplus') else None)
                for s in plan_for(base)]
    if key in ('park','parkdev','parkearly','parkearlydev','parknudge','parknudgedev'):
        base='duodev' if key.endswith('dev') else 'duo'
        return [dict(s,park=True,drop='nudge' if key.startswith('parknudge') else None,
                   turn='roll_early' if key.startswith('parkearly') else 'roll',steps=8800)
                for s in plan_for(base)]
    if key in ('nudge','dwell','nudgedev','dwelldev','trial','trialdev','earlyroll','earlyrolldev'):
        base='duodev' if key.endswith('dev') else 'duo'
        change='nudge' if key.startswith('nudge') else 'dwell' if key.startswith('dwell') else None
        return [dict(s,drop=change,turn='roll_early' if key.startswith('early') else 'roll',steps=8200)
                for s in plan_for(base)]
    if key in ('registered','regturn','regdev','regunder','regunderdev','regearly','regproject','regprojectdev','duo','duodev','duosoft','duosoftdev','duoearly','duoearlydev'):
        row=read(E/'cross/plan.json')[1]
        assert row['mode']=='reference' and row['adjust']
        scenes=(7458,5213,3190,5962) if key.endswith('dev') else (1217,3541,7621,6361)
        return [dict(row,scene=scene,steps=5750,angle=False,wipe=True,
                sponge='registered',retry=True,under=key.startswith(('regunder','regproject','duo')),method='project' if key.startswith(('regproject','duo')) and not key.startswith('duosoft') else 'soft',
                lid=key.startswith('duo'),
                turn='prealign' if key=='regearly' or key.startswith('duoearly') else ('turn' if key!='registered' else None),
                rng=3981+i)
                for i,scene in enumerate(scenes)]
    if key in ('turn','prealign','replicate','under','underdev','regression','referencedev'):
        row=read(E/'cross/plan.json')[1]
        assert row['mode']=='reference' and row['adjust']
        scenes=(7458,5213,3190,5962) if key.endswith('dev') else (1217,3541,7621,6361)
        return [dict(row,scene=scene,steps=5650,angle=False,wipe=True,
                turn=key if key in ('turn','prealign') else None,under=key.startswith('under'),
                rng=3981+i)
                for i,scene in enumerate(scenes)]
    if key=='restore':
        return examples([('cross',1,3100),('pickup',9,3600),('extended',3,3100),('compare',5,3500)])
    if key.endswith('-a') or key.endswith('-b'):
        return plan_for(key[:-2])[:2] if key.endswith('-a') else plan_for(key[:-2])[2:]
    if key in ('lift','retry','prove'):
        row=read(E/'cross/plan.json')[1]
        assert row['mode']=='reference' and row['adjust']
        return [dict(row,scene=scene,steps=4350,angle=False,wipe=True,
                     sponge='guided' if key=='retry' else None,retry=key=='retry',rng=3981+i)
                for i,scene in enumerate((1217,3541,7621,6361) if key!='prove' else (7458,5213,3190,5962))]
    if key in ('angle','contact','guided'):
        row=read(E/'cross/plan.json')[1]
        assert row['mode']=='reference' and row['adjust']
        return [dict(row,scene=scene,steps=3950,angle=key=='angle',wipe=True,
                     sponge='guided' if key=='guided' else None, rng=2951+i)
                for i,scene in enumerate((1217,3541,7621,6361))]
    raise ValueError(key)
def verify(root,pin):
    assert alive() and not (root/'STOP').exists()
    assert digest(root/'sources.json')==pin
    # Slurm executes the copied entry point. Freeze the controller at launch,
    # including jobs that later wait behind another array element.
    assert Path(__file__).resolve()==(root/'source/iteration/hybrid_launch.py').resolve()
    for path,sha in read(root/'sources.json').items():
        saved=root/'source'/path
        assert digest(saved)==sha, path
        if not path.startswith(('iteration/','pilot/','galbot_client/')):assert digest(path)==sha, path
    assert (root/'job.id').read_text().strip()==os.environ['SLURM_ARRAY_JOB_ID']
def frozen_parts(key):
    # A and B must run exactly the same actor, even when other configurations
    # are under development. Validation can change the collection wrapper only.
    if key not in ('rl-wall-b','rl-wall-eval'):return {}
    root=H/'rl-wall-a'
    assert digest(root/'sources.json')=='aba70f2e11765d81d299d6736b5ffb91c364e9cdb470171b1c7c5a6679c31330'
    entries=read(root/'sources.json')
    allow={'iteration/'+name+'.py'for name in (
        'hybrid_launch','hybrid_trial','feedback_client_trial','feedback_pair_worker')}
    files={}
    for name,sha in entries.items():
        if not name.startswith(('iteration/','pilot/','galbot_client/')):continue
        if key=='rl-wall-eval'and name in allow:continue
        path=root/'source'/name
        assert digest(path)==sha
        files[name]=path
    return files

def final_training_parent(jobs,prior,root):
    """Hand off one GPU only when a prior pilot has exactly one remaining task."""
    from hybrid_budget import serial_parents
    assert re.fullmatch(r'[0-9]+_[0-9]+',prior)
    parent=prior.split('_')[0]
    matches=[j for j in jobs if j[0].split('_')[0]==parent]
    if not matches:
        assert available(jobs)>0
        return []
    assert len(matches)==1 and matches[0][0]==prior
    j=matches[0]
    assert j[2]=='RUNNING' and j[-1]==1 and j[1] in ('ecm-hyb-release-both','ecm-hyb-pad-pivot','ecm-hyb-shift-balance')
    for path in H.glob('*/predecessor.txt'):
        assert path.read_text().strip()!=prior or path.parent==root and not (root/'job.id').exists()
    assert not any(v.split('_')[0]==parent for v in serial_parents().values())
    others=[x for x in jobs if x[0]!=prior]
    assert available(others)>=1
    return ['--dependency=afterany:'+prior]

def pilot_handoff(jobs,prior,root,key):
    """Reuse a single GPU after ALL array elements finish, even across restarts."""
    from shared_slots import throttle
    from hybrid_budget import serial_parents
    parent={'whole-motion':'recheck-pairs','unwind-pairs':'fixture-pairs','whole-soft':'wrist-level','whole-intent':'whole-sensing','whole-slide':'whole-support','whole-align':'whole-verified','whole-carry':'whole-motion','whole-contact':'unwind-pairs'}[key]
    assert root==H/key and re.fullmatch('[0-9]+',prior)
    assert (H/parent/'job.id').read_text().strip()==prior
    for path in H.glob('*/predecessor.txt'):
        assert path.read_text().strip().split('_')[0]!=prior or path.parent==root
    group=[j for j in jobs if j[0].split('_')[0]==prior]
    if not group:
        assert available(jobs)>0
        return []
    assert all(j[0].startswith(prior+'_') and j[1]=='ecm-hyb-'+parent and
               j[-1]==1 and j[2] in ('PENDING','RUNNING') for j in group)
    assert sum(j[2]=='RUNNING'for j in group)<=1
    if len(group)>1:
        pend=next(j for j in group if j[2]=='PENDING')
        assert throttle(prior,pend[0])==1
    assert not any(v.split('_')[0]==prior for v in serial_parents().values())
    assert available([j for j in jobs if j not in group])>=1
    return ['--dependency=afterany:'+prior]


def submit(name,key,cap,minutes=32,predecessor=None):
    assert __debug__ and re.fullmatch('[a-z0-9-]{2,39}',name) and 1<=cap<=10 and 3<=minutes<=660
    root=H/name
    (root/'logs').mkdir(exist_ok=True,parents=True)
    with (D/'match-submit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert alive() and not (root/'STOP').exists() and time.time()+(minutes+1)*60<LIMIT
        if (root/'job.id').exists():
            print('Already dispatched',(root/'job.id').read_text())
            return
        plan=plan_for(key)
        assert all(0<s['steps']<=45000 and s['scene'] in range(10001) and 'scene' not in s['reference'] for s in plan)
        from htx_jobs import logical,record
        jobs=logical(queue())
        label='ecm-hyb-'+name
        dep=[]
        if predecessor is not None and key.startswith('dock-'):
            # Reserve one completed evaluation array's slots. Slurm waits on the
            # parent array ID so all its running and queued elements must exit.
            assert re.fullmatch(r'[0-9]+',predecessor) and 1<=cap<=3
            assert key in ('dock-full','dock-yaw','dock-repeat')
            prev=[j for j in jobs if j[0].split('_')[0]==predecessor]
            for p in H.glob('*/predecessor.txt'):
                assert p.read_text().strip()!=predecessor or (p.parent==root and not (root/'job.id').exists())
            if prev:
                assert all(j[1].startswith('ecm-g1eval-') and j[1].endswith('-20k-matched') and j[-1]==1 for j in prev)
                from shared_slots import throttle
                assert throttle(predecessor,prev[0][0])==3
                dep=['--dependency=afterany:'+predecessor]
        elif predecessor is not None and key in ('whole-motion','unwind-pairs','whole-soft','whole-intent','whole-slide','whole-align','whole-carry','whole-contact'):
            assert cap==1
            dep=pilot_handoff(jobs,predecessor,root,key)
        elif predecessor is not None and key in ('rl-wall-a','rl-wall-b'):
            assert cap==1
            dep=final_training_parent(jobs,predecessor,root)
        elif predecessor is not None:
            assert key.startswith('panel-') and cap==1 and re.fullmatch(r'[0-9]+(_0)?',predecessor)
            matches=[j for j in jobs if j[0]==predecessor]
            # Transfer one slot only from an existing one-GPU standalone trial.
            # A separate Slurm dependency enforces this even if the chat exits.
            for p in H.glob('*/predecessor.txt'):
                assert p.read_text().strip()!=predecessor or p.parent==root and not (root/'job.id').exists()
            if matches:
                assert len(matches)==1 and matches[0][1].startswith(('ecm-hyb-free-','ecm-diag-roll-early-'))
                assert matches[0][2]=='RUNNING' and matches[0][-1]==1
                dep=['--dependency=afterany:'+predecessor]
            else:
                assert not matches and available(jobs)>0
        paired=key in ('rl-wall-a','rl-wall-b','rl-wall-eval','demo-down','finger-sense','recheck-pairs','wrist-load','unwind-pairs','fixture-pairs','wrist-level')
        if paired:assert len(plan)==(16 if key in ('demo-down','finger-sense','recheck-pairs','wrist-load','unwind-pairs','fixture-pairs','wrist-level') else 24) and (not dep or cap==1)
        parallel=key in ('whole-compliance','whole-origin','whole-tangent','whole-restraint','whole-shear','whole-focus','whole-envelope','whole-supported','whole-descent','whole-touch','whole-recontact','whole-cleaning','whole-landing','whole-preshape','whole-glide','whole-grip','whole-shift','whole-mount','whole-transit','whole-feedback','whole-release','whole-pivot','whole-pressure','whole-clearance','whole-support','whole-verified','whole-motion','whole-soft','whole-intent','whole-slide','whole-align','whole-carry','whole-contact')
        if parallel:
            assert len(plan)==20 and not paired and (not dep or cap==1 and key in ('whole-motion','whole-soft','whole-intent','whole-slide','whole-align','whole-carry','whole-contact'))
            from feedback_pair_worker import cases
            for i in range(10):assert cases(plan,i)==(2*i,2*i+1)
        dual=paired or parallel
        total=len(plan)//2 if dual else len(plan)
        worker='pilot/feedback_pair.sh' if dual else 'pilot/hybrid.sh'
        slots=min(total,cap) if dep else min(total,cap,available(jobs))
        assert slots and all(a[1]!=label for a in jobs)
        atomic(root/'plan.json',json.dumps(plan,indent=2))
        files=[root/'plan.json',worker,'chamber_server.local.json','run_sim.sh'] + [
            'iteration/'+x+'.py' for x in ('hybrid_benchmark','hybrid_trial','hybrid_launch','frontier_chain',
            'approach_confirm','guarded_pickup','carry_policy','packing_live','finish_policy','intent_recenter','intent_goal_live')]
        if any(r.get('angle') for r in plan):files+=['iteration/night_chain_angle_policy.py','iteration/phase_advance.py']
        if any(r.get('wipe') for r in plan):files+=['iteration/hybrid_wipe.py','iteration/hybrid_chain.py','iteration/night_chain.py','iteration/hybrid_retry.py','iteration/wipe_anchor.py','iteration/wipe_tilt.py','iteration/night_wipe_policy.py','iteration/night_wipe_faces.py','iteration/frontier_wipe.py','iteration/phase_sponge_hold.py','iteration/landing_policy.py','iteration/additional_lid.py','iteration/mv_pick.py','iteration/rim_follow.py','iteration/sponge_follow.py']
        if any(r.get('release_guard')=='intent' for r in plan):files+=['iteration/feedback_release_intent.py']
        if any(r.get('sponge') for r in plan):files+=['iteration/hybrid_sponge.py','iteration/g1_world_codec.py','iteration/g1d6_codec.py','iteration/kinematics.json','out/recheck/hybrid-sponge/fit.json','out/recheck/intent-wipe/fit.json']
        files+=['iteration/hybrid_budget.py','iteration/kinematics.json','iteration/heading_trace.py',
                'iteration/geometry.py','iteration/settled_lid.py','iteration/landing_model.py',
                'iteration/tray_geometry.py','iteration/packing_continuity.py','iteration/seat_check.py',
                'iteration/night_chain_angle_policy.py','iteration/phase_advance.py']
        if any(r.get('sponge') in ('registered','confirm') for r in plan):files+=['iteration/hybrid_sponge_seat.py','iteration/hybrid_sponge_box.py','iteration/hybrid_sponge_texture.py']
        if any(r.get('sponge')=='confirm' for r in plan):files+=['iteration/hybrid_confirm.py']
        if any(r.get('turn') for r in plan):files+=['iteration/hybrid_wipe_v2.py','out/recheck/night-roll/fit.json']
        if any(r.get('center') for r in plan):files+=['iteration/hybrid_center.py','out/recheck/claude-evidence/center-fit.json','iteration/intent_replace.py','out/recheck/intent-replace/goals.pt']
        if any(r.get('park') in ('stance','advance') for r in plan):files+=['iteration/feedback_workspace.py']
        if any(r.get('park') for r in plan):files+=['iteration/hybrid_floor_park.py','out/recheck/hybrid-sponge/floor-fit.json']
        if any(r.get('drop') for r in plan):files+=['iteration/hybrid_drop.py','out/recheck/hybrid-sponge/drop/proposal.json','iteration/rim_anchor.py','iteration/carry_data.py','out/finish/occupied.npy']
        if any(r.get('turn') in ('cruise','steer') for r in plan):
            files+=['iteration/feedback_cruise.py','iteration/feedback_roll.py','iteration/hybrid_wipe_v3.py']
        if any(r.get('turn') in ('brake','swing') for r in plan):
            files+=['iteration/feedback_carry_guard.py','iteration/feedback_roll.py','iteration/hybrid_wipe_v3.py']
        if any(r.get('turn') in ('reach','reserve') for r in plan):
            files+=['iteration/feedback_reach.py','out/recheck/field/pad-carry-reach-v1.json',
                    'iteration/feedback_roll.py','iteration/hybrid_wipe_v3.py']
        if any(r.get('turn') in ('align_early','align_track','world_jaw','world_shaft','world_load','world_depth') for r in plan):files+=['iteration/feedback_roll.py']
        if any(r.get('turn')=='world_depth' for r in plan):
            files+=['iteration/feedback_near_depth.py','out/recheck/field/near-risk-34.json']
            repo='.cache/hub/models--depth-anything--Depth-Anything-V2-Small-hf/snapshots/5426e4f0f36572d16453bbda7a8389317b1bef99'
            files+=[repo+'/'+k for k in ('config.json','preprocessor_config.json','model.safetensors')]
        if any(r.get('turn') in ('world_jaw','world_shaft','world_load','world_depth') for r in plan):
            files+=['iteration/feedback_pad_frame.py','out/recheck/field/pad-frame-v1.json']
        if any(r.get('turn') in ('roll','roll_early','align_early','align_track','world_jaw','world_shaft','world_load','world_depth') for r in plan):files+=['iteration/hybrid_wipe_v3.py']
        if any(r.get('lid') for r in plan):files+=['iteration/hybrid_lid.py','iteration/night_lid_net.py',
             'out/recheck/night-lid-data/models/appearance.pt','out/recheck/night-lid-data/models/temporal.pt']
        if any(r.get('under') for r in plan):files+=['iteration/hybrid_under.py','iteration/hybrid_open.py','out/recheck/claude-evidence/under-fit.json',
             'iteration/g1_world_codec.py','iteration/g1d6_codec.py']
        if any(r.get('wallctl') in ('pad','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['iteration/feedback_settle.py']
        if any(r.get('wallctl') in ('floor','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['iteration/feedback_floor_support.py']
        if any(r.get('transport_forecast') for r in plan):
            files+=['iteration/feedback_transport_hook.py']
        if any(r.get('reach_forecast') or r.get('transport_forecast') for r in plan):
            files+=['iteration/feedback_reach_hook.py','iteration/feedback_reach_lookahead.py',
                'out/recheck/tilt.npz','out/recheck/floor.npz','out/recheck/models/anchor-onpolicy-0.npz']
        if any(r.get('approach_planner') for r in plan):files+=['iteration/feedback_grasp_plan.py']
        if any(r.get('lift_mode') for r in plan):
            files+=['iteration/feedback_lift.py','out/recheck/field/lift-orientation-v1.json']
        if any(r.get('insertion') in ('unload','coupled','momentum','flexible','reactive') for r in plan):
            files+=['out/recheck/field/hinge-v1.json','iteration/feedback_hinge.py']
        if any(r.get('insertion') for r in plan):
            files+=['iteration/feedback_insertion.py','out/recheck/field/install-offset-v1.json',
                    'out/recheck/field/install-level-v1.json']
        if any(r.get('late') for r in plan):
            files+=['iteration/'+n+'.py' for n in ('hybrid_later','hybrid_after','hybrid_install','hybrid_seated',
                'frontier_replace','frontier_replace_fit','frontier_replace_retry','intent_replace',
                'intent_replace_contact','intent_replace_train','intent_replace_cache','rim_anchor','ground_data',
                'night_close_policy','night_close_fit','night_close_data','night_pose','tray_geometry')]
            files+=['out/recheck/'+n for n in ('intent-install/profile.json','intent-contact/workspace.json',
                'intent-replace/goals.pt','night-close/route.json','night-close/side.pt','floor.npz','night-faces/fit.json')]
            files+=['out/finish/'+n for n in ('head.json','occupied.npy','rim-drive.npz','marker.npz')]
        if any(r.get('dock') for r in plan):
            files+=['iteration/hybrid_dock.py','out/recheck/dock/train.json']
        if any(r.get('feedback') for r in plan):
            files+=['iteration/feedback_live.py','iteration/aim_policy.py','iteration/lid_guard.py',
                    'out/finish/lid/prototypes.npy','out/approach-study/confirm/lid-evidence-v1.npz']
        if any(r.get('rail') for r in plan):
            files+=['iteration/feedback_base.py','iteration/hybrid_dock.py','out/recheck/dock/feedback-targets.json']
        if any(r.get('seating') for r in plan):
            files+=['iteration/feedback_seat_live.py','iteration/feedback_views.py','iteration/feedback_verifier.py',
                    'out/finish/rim-fit.npz','iteration/finish_pack.py']
            files+=['out/recheck/dock/seating/'+k+'-'+str(s)+'.pt'
                for k in ('head','hand','fusion') for s in (7,23,47)]
        if any(r.get('wallctl') in ('support','dwell','both','relief','bridge','egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['iteration/feedback_contact_control.py']
        if any(r.get('wallctl') in ('support','both','bridge','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['iteration/feedback_retained.py','out/recheck/field/retained-wrist-v1.json']
        if any(r.get('wallctl') in ('egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['iteration/feedback_exit.py']
        if key in ('fixture-pairs','unwind-pairs','recheck-pairs'):
            files+=['iteration/feedback_pair_worker.py']
        if key=='finger-sense':
            files+=['iteration/feedback_pair_worker.py','iteration/feedback_fingers.py']
        if any(r.get('wrist_response') for r in plan):
            files+=['iteration/feedback_wrist_response.py','iteration/feedback_fingers.py']
        if parallel or key in ('wrist-load','wrist-level'):
            files+=['iteration/feedback_pair_worker.py']
        if key=='demo-down' or any(r.get('wrist_response') or r.get('early_descent') for r in plan):
            if key=='demo-down':files+=['iteration/feedback_pair_worker.py']
            files+=['iteration/feedback_downstroke.py','iteration/feedback_down_fit.py',
                    'out/recheck/field/contact-down-train-v1.json']
        if key=='rl-wall-eval':
            assert all('probe_weights'in r and 'learn_draw'not in r and r['interface']=='participant' for r in plan)
            files+=['iteration/feedback_pair_worker.py','iteration/feedback_contact_freeze.py','iteration/feedback_lateral_choice.py',
                    'out/recheck/contact-learning/registered.json','out/recheck/contact-learning/actor-v1.json']
        if any('learn_draw'in r for r in plan):
            assert all('learn_draw'in r and r['interface']=='participant' for r in plan)
            files+=['iteration/feedback_pair_worker.py','iteration/feedback_contact_learn.py','iteration/feedback_lateral_choice.py','out/recheck/contact-learning/registered.json']
        if any(r.get('wallctl') in ('pressure_window','responsive','supported','verified','motion','soft_load')for r in plan):
            files+=['iteration/feedback_pressure_window.py']
        if any(r.get('wallctl') in ('repress','supported','verified','motion','soft_load','travel_retry','responsive')for r in plan):
            files+=['iteration/feedback_press_retry.py','iteration/feedback_slide.py']
        if any(r.get('wallctl') for r in plan):files+=['iteration/feedback_wipe.py']
        if any(r.get('field') is not None for r in plan):
            files+=['iteration/feedback_field.py','iteration/feedback_field_fit.py','iteration/feedback_field_data.py']
            files+=list(sorted(set('out/recheck/field/style-'+str(r['field'])+'-'+str(r['support'])+'.npz'
                          for r in plan if r.get('field') is not None)))
        if any(r.get('memory') for r in plan):
            files+=['iteration/feedback_memory.py','iteration/feedback_memory_fit.py','iteration/hybrid_drop_fit.py',
                    'out/recheck/field/memory-v1.json','iteration/rim_policy.py','iteration/rim_track.py',
                    'iteration/rim_anchor.py','iteration/pack_gate.py']
        if any(r.get('object_frame') for r in plan):
            files+=['iteration/feedback_part.py','out/recheck/hybrid-sponge/drop/proposal.json',
                    'iteration/rim_policy.py','iteration/rim_track.py','iteration/rim_anchor.py','iteration/pack_gate.py']
        if any(r.get('wallctl') in ('tilt','deep','light','swing','flex','retain','steady','combined','corridor','edge','incline','support','dwell','both','relief','bridge','egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):
            files+=['iteration/feedback_tilt.py','out/recheck/field/pad-pose-v1.json']
        if any(r.get('wallctl') in ('swing','flex','combined') for r in plan):
            files+=['iteration/feedback_turn.py','iteration/night_wipe_shift.py','out/recheck/field/entry-pose-v1.json']
        if any(r.get('wallctl') in ('corridor','edge','incline','support','dwell','both','relief','bridge','egress','withdraw','floor','reserve','pad','sense','combine','margin','pivot','center','balance','coordinated','travel','repress','supported','verified','motion','soft_load','travel_retry','pressure_window','responsive') for r in plan):files+=['out/recheck/field/transfer-clearance-v1.json']
        if any(r.get('map_tray')for r in plan):files+=['iteration/feedback_occlusion.py']
        files+=['iteration/htx_jobs.py']
        if any(r.get('interface')=='participant' for r in plan):
            files+=['iteration/feedback_client_trial.py']+['galbot_client/'+v+'.py'for v in ('actions','client','hybrid_backend','__init__')]
        frozen=frozen_parts(key)
        freeze=key.startswith('panel20-lock') or key=='finish-repeat'
        if freeze:
            win=H/'finish-fast'
            original=read(win/'sources.json')
            oldplan=str(win/'plan.json')
            assert digest(win/'source'/oldplan)==original.pop(oldplan)
            assert all(digest(win/'source'/k)==v for k,v in original.items())
            assert all(digest(k)==v for k,v in original.items() if not k.startswith('iteration/'))
            pins={str(root/'plan.json'):digest(root/'plan.json'),**original}
            atomic(root/'source-reference.json',json.dumps(dict(job=101104,run=0,sha256=digest(win/'sources.json'),
                shared_rng=3982,files=len(original)),indent=2))
        else:pins={str(p):digest(frozen.get(str(p),p)) for p in files}
        for path,sha in pins.items():
            dest=root/'source'/str(path)
            dest.parent.mkdir(exist_ok=True,parents=True)
            src=win/'source'/path if freeze and path in original else frozen.get(path,Path(path))
            dest.write_bytes(src.read_bytes())
            assert digest(dest)==sha
        atomic(root/'sources.json',json.dumps(pins,indent=2))
        sha=digest(root/'sources.json')
        if not dep:assert available(queue())>=slots
        if dep:atomic(root/'predecessor.txt',predecessor)
        job=shell('sbatch','--parsable',*dep,'-p','raus','-c','18' if dual else '9','--mem=168G' if dual else '--mem=88G','--gres=gpu:1','--no-requeue',
            '--time='+str(minutes),'--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            f'--array=0-{total-1}%{slots}','-J','htx','-o',str(root/'logs/%A-%a.log'),
            worker,name,sha).split(';')[0].strip()
        assert job.isdigit()
        atomic(root/'job.id',job)
        record(job,label)
        print(stamp(),job,name,slots,flush=True)
        with Path('log.md').open('a') as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            if key=='unwind-pairs':
                log.write(f'\n### {stamp()} · Relieve a sideways pull during supported release\n\nJob {job} compares eight paired starts using coordinated r07 and the same policy with one feedback change. A supported downward release with both downward lag and horizontal tip lead over 60 mm can take up to three 5 mm steps toward the measured wrist. Each step must reduce both wrist and tip offset. No earlier intervention or relaxed support, release, tracking or inspection criteria. Count activations and all paired outcomes. Up to {slots} pairs simultaneously.\n')
                return
            if key=='fixture-pairs':
                log.write(f'\n### {stamp()} · Contact after nominal height\n\nJob {job} starts eight local matched trials. Three repeats at each of two prior installation stalls and two known successes. Compare the same participant with or without a small axial approach. At the nominal height require twelve slow observations and three new estimates of in-hand position. Limit the axial command increment to 1.5 mm. Keep support, release and seating checks unchanged. Count any actual intervention and compare after the trigger. Up to {slots} pairs at once.\n')
                return
            if key=='wrist-level':
                log.write(f'\n### {stamp()} · Align the wrist before another final-wall attempt\n\nJob {job} on eight paired development starts. Same coordinated version in both arms. The treatment detects weak wrist response and can request a second approach only after a normal withdrawal, a retained grip and a short alignment under the original limits. Recheck grip, height, direction and motion before another approach. No extra contact time or larger pressure request. Verify actual retry, score after the retry and final outcome separately. At most {slots} pairs at once.\n')
                return
            if key=='wrist-load':
                log.write(f'\n### {stamp()} · Can wrist deflection identify a missed press in time to recover?\n\nJob {job} compares a coordinated participant to the same participant with a final-wall wrist check on eight selected starts. Leave the first pass unchanged. Compare shaft pitch before, during and after a normal press. On weak response or insufficient measured depth, request one lower retry with a demonstration-derived downward stroke only after full withdrawal and six clear grip samples. No repeated attempts or changed pressure limits. Count new wall credit after reentry separately from incidental differences and compare full task scores. Up to {slots} pairs.\n')
                return
            if key=='recheck-pairs':
                log.write(f'\n### {stamp()} · Paired check of recovery after late floor movement, wall slip and stalled disk withdrawal\n\nJob {job} compares the coordinated client with a single recovery configuration on eight selected starts. Extra contact time requires late finger motion on the floor. A single unloaded wall retry can adjust roll or pitch. A hand that has opened but drifted can recenter under bounded motion. A stuck opening may unload once. Keep all original release and pressure checks. Compare the entire episode, record opportunities and actual changes, and count every outcome. Up to {slots} pairs concurrently.\n')
                return
            if key=='finger-sense':
                log.write(f'\n### {stamp()} · Verify the final wall using measured finger motion\n\nJob {job} compares the same coordinated participant with and without finger feedback on eight selected development starts. Recheck an unloaded moving approach. Retry once at a lower height after weak response only if the first pass withdrew normally and grip is intact. No change to pressure cutoffs or support requirements. Record actual intervention and all outcomes. Up to {slots} simultaneous pairs.\n')
                return
            if key=='demo-down':
                log.write(f'\n### {stamp()} · Early vertical motion on the last wall\n\nJob {job} compares the standard coordinated participant and the expert-derived allowance from the 18 matched training examples on eight paired development starts. Both run to normal completion or a stop. No grip, pressure, contact duration or release limit changes. Measure actual descent separately from what was requested. At most {slots} GPUs.\n')
                return
            if key=='rl-wall-eval':
                log.write(f'\n### {stamp()} · Validation of frozen contact actor\n\nJob {job} evaluates one learned decision against no lateral change on the 12 held-out starts with identical pressure limits. Both use the complete participant session. No training outcomes or new updates in this comparison. Maximum {slots} GPUs.\n')
                return
            if paired:
                assert key in ('rl-wall-a','rl-wall-b')
                log.write(f'\n### {stamp()} · Randomized training {name}\n\nJob {job} pairs {len(plan)} randomized training trials on {total} new starts, with two isolated simulator and actor processes per assigned GPU. Maximum {slots} GPUs at once. The decision during free motion before the last wall is sampled independently of the starting configuration. All rewards are read after the episode stops. Do not pool these cases into any autonomous assessment. [Assignment]({(root/"plan.json").resolve()})\n')
                return
            if key=='whole-compliance':
                log.write(f'\n### {stamp()} · Reduce lateral tracking error during jaw opening\n\nJob {job} adds one release intervention to whole-origin. On 255 development withdrawals, 21 of 28 timeouts showed a second finger load after first opening. A logistic model estimates this from public observations through tick 12 of opening. It can shorten both wrist and tip requests up to 2.5 mm per update, for at most three updates. No change to support, grip, base, withdrawal or verification. Check actual activations against second loads, seating, closure and score. Stop if there is no evidence of transfer.\n')
            if key=='whole-origin':
                log.write(f'\n### {stamp()} · Measure the unloaded wrist before returning to the final wall\n\nJob {job} adds the calibrated retry to the sensing profile with finger support. After an ambiguous normal press require little finger activity, measured withdrawal and a retained grip. If the free approach gave no reference, use four matched observations early in cleared alignment and require a second independent stable interval. Keep the pressure stop, withdrawal, first approach, time budget, single retry and exit checks. Separate retry requests, actual new contacts and new credits. At most {slots} simultaneous GPUs at launch.\n')
                return
            if key=='whole-tangent':
                log.write(f'\n### {stamp()} · Keep the adjustment after a confirmed first-wall slide\n\nJob {job} retains whole-shear detection and the existing measured pressure and exit limits. After an unloaded folded slide, wait for actual settling, pivot about the wall tangent instead of the wrist axis and verify settled motion before one new approach. Preserve the unloaded orientation through that attempt. Record requests, physical response, surface credit, complete wipes and total score. At launch at most {slots} GPUs.\n')
                return
            if key=='whole-restraint':
                log.write(f'\n### {stamp()} · Suppress redundant retries on the last wall\n\nJob {job} checks the whole-sensing settings on all 20 starts in the current runtime. Ignore global depth alone as evidence of a missed normal dwell. Accept repeated finger strain at a steady tip as evidence against an optional second press. Keep pressure, image validity, withdrawal, release and post-wipe stages intact. Count confirmed first contacts, missed contacts, avoided retries, successful withdrawals and finished episodes. Initial limit {slots} GPUs.\n')
                return
            if key=='whole-shear':
                log.write(f'\n### {stamp()} · Look for a sideways slip with low finger load\n\nJob {job} changes only detection on the first wall of whole-cleaning. On folded approaches require sustained lateral drift, reduced visible pad area, fresh held observations and little finger strain, including during withdrawal. Use the original clearance, pitch, second-approach and retraction checks. At most one second press. Count detections, verified re-approaches, recovered surface points and final scores. Up to {slots} GPUs at launch.\n')
                return
            if key=='whole-focus':
                log.write(f'\n### {stamp()} · Test lid visibility across backgrounds\n\nJob {job} changes only the camera evidence for whole-cleaning on the same 20 starts. Following left-arm transfer, require a settled lid, two confident networks over fresh views, persistent central template agreement and continued broad-view evidence. Record extra permissions, actual opening order, extraction, complete wipes and full score. At launch up to {slots} GPUs.\n')
                return
            if key=='whole-envelope':
                log.write(f'\n### {stamp()} · Shorten both requests when placement stalls under load\n\nJob {job} uses the supported-clearance candidate on the same 20 starts. A single short relief interval requires two consecutive off-centre lower observations with lateral and vertical tip errors above their demonstrated bounds. Decrease both commands within the original tracking limits. Keep the release radius, support, camera and stage checks and all earlier tasks unchanged. Count actual corrections, placement, visual confirmation and closure. Initial maximum {slots} GPUs.\n')
                return
            if key=='whole-supported':
                log.write(f'\n### {stamp()} · Check a completed far-wall withdrawal separately\n\nJob {job} uses the adjusted pickup, progressive withdrawal and motion test of whole-cleaning. After an interrupted far-wall press, require the existing sustained support test and complete clearance, a retained grip and light residual load before moving to the last wall. Keep all pressure cutoffs and contact commands. No entry relief or other final-wall changes. Measure the actual handoff and subsequent wall and placement points. Up to {slots} GPUs.\n')
                return
            if key=='whole-descent':
                log.write(f'\n### {stamp()} · Follow demonstrated descent speed on high-risk placement approaches\n\nJob {job} retains the complete touch comparison. Change only the vertical request for a risky placement between 123 and 50 mm above the original grasp. Use measured wrist and grip history, the estimated part residual and median requested motion from the training demonstrations. No changes to gripper opening, clearance, supported release or success checks. Inspect all 20 starts for intervention, seat and closure. At launch the limit is {slots} GPUs.\n')
                return
            if key=='whole-touch':
                log.write(f'\n### {stamp()} · Recognize an unloaded sponge from the hand and camera\n\nJob {job} tests two additional reasons to request one calibrated final-wall re-approach. On a full weak press require small wrist deflection, finger linkage response and image change. After an early pressure stop require a short compression that has returned to its unloaded aperture. Retain the original withdrawal, measured alignment, detection, grip and pressure vetoes. Compare each signal and actual recovery with the previous profile on the same 20 starts. At launch the limit is {slots} GPUs.\n')
                return
            if key=='whole-recontact':
                log.write(f'\n### {stamp()} · Test free-space wrist calibration after a weak final wipe\n\nJob {job} adds only the calibrated retry to the open-hand, withdrawal and final-wall checks. A single re-approach requires a weak wrist response, little finger displacement, measured clearance and a retained grasp. Match any stationary tracking bias to the same hand before its approach. Preserve all pressure and timing limits. Compare actual retries, recovered wall contacts and completed tasks against the same 20 starts. At launch the limit is {slots} GPUs.\n')
                return
            if key=='whole-cleaning':
                log.write(f'\n### {stamp()} · Carry the adjusted sponge grasp through first-wall withdrawal and the final wall\n\nJob {job} preserves the open-hand policy and adds two observation checks on the same 20 development starts. An incomplete withdrawal may continue only with recent, measured progress and secure grip. A last-wall approach may continue at normal limits while the tip is still advancing under a static jaw offset. Compare to the original lead and to the grasp change alone. Separate first-wall credit, complete wipes, placement and closure. At most {slots} GPUs.\n')
                return
            if key=='whole-landing':
                log.write(f'\n### {stamp()} · Reduce downward motion as the replacement approaches its mount\n\nJob {job} uses the same 20 development starts and the original verified profile. A fitted model estimates risk from wrist lag, lateral residual, current and changing grip and descent speed. Limit the vertical request for at most four commands on risky approaches. Retain the original grip, position, pressure and visual release checks. Measure physical correction, placement, verified withdrawal and final score. At most {slots} GPUs.\n')
                return
            if key=='whole-preshape':
                log.write(f'\n### {stamp()} · Predict the sponge offset with the hand still open\n\nJob {job} evaluates a single adjustment on the original verified policy over the same 20 development resets. Three images and grip-frame error readings predict lateral offset before closure. If the forecast lies outside the central observed grasp range, recenter by at most six millimetres. Keep all existing camera, jaw, reach and release gates. Measure impact on both walls, the grasp and subsequent steps. Maximum {slots} GPUs.\n')
                return
            if key=='whole-glide':
                log.write(f'\n### {stamp()} · Distinguish a static grip offset from last-wall contact\n\nJob {job} compares the verified policy on the same 20 development positions. During a first approach with a securely held sponge, defer the contact decision for at most 124 ticks and 25 mm while the tip advances under a steady jaw angle. Continue with the usual speed and pressure limits. Stop deferring if motion slows or load changes. Record interventions and lost or gained credits. At most {slots} GPUs.\n')
                return
            if key=='whole-grip':
                log.write(f'\n### {stamp()} · Align an obstructed grip before the first wall\n\nJob {job} checks an observation-based first approach on the unchanged lead. When the elbow is folded, use the wrist marker and grip estimate to bound excess shaft tilt. When the forearm has reached its rotation limit, resume an interrupted alignment only in confirmed free motion as that joint moves away from the limit. Track corrections and new credits independently. The order changes to inspect earlier misses first. At most {slots} GPUs.\n')
                return
            if key=='whole-shift':
                log.write(f'\n### {stamp()} · Isolate the 16 mm free approach to the last wall\n\nJob {job} uses the original verified participant on the same 20 starts. Apply the learned policy’s only selected motion when advancing with retained grip in the free approach. Allow no lateral correction under load or during a second approach. Record use of the correction, preceding surfaces, last wall, subsequent milestones and complete scores. Maximum {slots} GPUs.\n')
                return
            if key=='whole-mount':
                log.write(f'\n### {stamp()} · Check load when the replacement meets the edge of the mount\n\nJob {job} runs one policy on all 20 starts. Keep the transfer, contact and closure checks. A wrist rotating under sustained load with a stalled approach can shorten the existing vertical request once. Preserve the previous XY and orientation during relief, all support and release checks, and the visual seating requirement. Track activation and actual later outcomes. Maximum {slots} GPUs in parallel.\n')
                return
            if key=='whole-transit':
                log.write(f'\n### {stamp()} · Check the handoffs between wipes and after placement\n\nJob {job} runs the same integrated participant on the 20 development starts. Keep the two feedback checks. Allow visibly progressing clearance, a single small vertical unloading adjustment on persistent oscillation, and measured support before an interrupted far press. Original withdrawal, alignment, contact and load checks remain. Enable the guarded replacement and stationary heading check. Count each intervention separately from the complete score and keep all regressions. Up to {slots} GPUs.\n')
            if key=='whole-feedback':
                log.write(f'\n### {stamp()} · Restore wall contact after a verified miss signal\n\nJob {job} evaluates both corrections on all 20 development starts. A slipping first-wall press with two low headings can trigger a small unloaded shaft roll. A final press with weak wrist and finger response can trigger a new approach after full withdrawal. The stationary residual must match the same arm before its original approach when the fixed tolerance cannot be achieved. All original force cutoffs and single-retry limits remain. Quantify fresh contacts after each intervention and full scores with paired losses. At most {slots} GPUs and two isolated sessions per GPU.\n')
            if key=='whole-release':
                log.write(f'\n### {stamp()} · Replacement clearance and closing handoff\n\nJob {job} repeats the same lead on all 20 development starts. Before releasing the replacement it leaves every command unchanged. In a narrow finger reload window after opening, shorten the existing lift offset. If eligible after confirmed seating, clear the hands and correct heading in place before starting the learned route. Verify action changes and actual placement and closure, including all regressions. Up to {slots} GPUs with two sessions per GPU.\n')
            if key=='whole-pressure':
                log.write(f'\n### {stamp()} · Last-wall pressure recovery\n\nJob {job} repeats the same lead on all 20 development starts. The only change is one optional re-entry after measured full clearance from an interrupted last-wall press. Keep the original pressure cut-out, grip and motion limits. Record actual re-entries, resulting contact, blocked and restored later milestones and matched losses. The test uses up to {slots} GPUs with two independent sessions per GPU.\n')
            if key=='whole-pivot':
                log.write(f'\n### {stamp()} · Verify first-wall settling under vertical load\n\nJob {job} keeps the original wrist pivot and motion limits. Check the actual lateral tracking, measured motion and change in vertical error during withdrawal. An existing, stable vertical offset can keep the total error above 6 mm even when the grip has settled. Require both a measured pivot and new physical contact to claim a fix. Compare against the frozen lead. Up to {slots} GPUs.\n')
            if key=='whole-clearance':
                log.write(f'\n### {stamp()} · First-wall finger clearance\n\nJob {job} repeats the fixed 235-point participant on the same 20 development starts with only the unloaded wrist correction enabled. Require a positive slip alert, no late linkage load, actual retreat, fresh grip, stable position and measured direction change. Keep the first approach, normal command, contact time and later sequence unchanged. Count triggered motion, settled retries, wall credit, costs to successful starts and the full score separately. Up to {slots} jobs in parallel.\n')
                return
            if key=='whole-contact':
                log.write(f'\n### {stamp()} · Distinguish brief wrist motion from sustained contact\n\nJob {job}. Use r16 plus r15 wrist alignment and a new two-sided check after the first final-wall retreat. Only suppress a retry for a measured release of finger and tracking displacement after sustained depression. Check a bend that reverses during the requested hold for re-entry with the existing load, approach and withdrawal limits. No extra pressing time or depth. Same profile on all 20 starts, at most {slots} GPUs. Count new and suppressed decisions separately from actual wipe and final scores.\n')
                return
            if key=='whole-carry':
                log.write(f'\n### {stamp()} · Recovery after camera obstruction or slow arm motion\n\nJob {job}. Fixed r10 profile plus a new multiview rebound check during a decline veto, a guarded forecast for a shorter sponge reach and a bounded extension while withdrawal is measurably progressing. No direct change to pressure, placement or completion criteria. Compare 20 starts against both r10 and r07 and inspect actual triggers separately. Up to {slots} GPUs, two isolated simulations per GPU.\n')
                return
            if key=='whole-align':
                log.write(f'\n### {stamp()} · Let weak final-wall contacts settle after withdrawal\n\nJob {job}. Compare to r14. Verify the same clearance and grip before starting another approach. If the rearward tracking correction is cancelled by the old position target, shorten the forward lead up to 0.75 mm per update and 2.5 mm total. Keep timing and all stability bounds. Also check a short reach with small wrist bend and no detected linkage load. Count actual interventions, acknowledged wall contacts and carry-through on all starts. Up to {slots} GPUs.\n')
                return
            if key=='whole-slide':
                log.write(f'\n### {stamp()} · Persistent slide on the first wall\n\nJob {job}. Same participant as r13 plus one optional observation window before leaving the first wall. A high-heading arm posture adjacent to the previous range now requires a sustained shift by 28 ticks and through 40 ticks. Every existing grip, unloaded pose, movement and pressure limit still applies. Count changed pitch requests and any new missed wipes. One fixed profile on every development start. Up to {slots} GPUs, two independent sessions per GPU.\n')
                return
            if key=='whole-intent':
                log.write(f'\n### {stamp()} · Check a learned release cue on settled placements\n\nJob {job}. Pair by start with r12 and r07. One identical profile for 20 starts, two independent sessions per GPU, up to {slots} GPU. On a centred, settling load, two successive release windows similar to those in expert demonstrations can open the hand. Keep the normal support path, actual opening and visual seat checks. Record triggers separately. Stop counting this as useful if it increases rejected or lost replacements.\n')
                return
            if key=='whole-soft':
                log.write(f'\n### {stamp()} · Check delayed landing and reduce pressure when wrist support changes\n\nJob {job}. Same profile on all 20 development starts. A light late impact may keep the floor command unchanged for 16 more ticks. A rapid vertical change near the last wall with a measurable jaw change but minimal pitch response may trim the forward command once. Never increase lead or lower the floor target. Compare with both 101674 and 102749. Track actual interventions apart from overall scores. Up to {slots} GPUs, two independent simulations per GPU.\n')
                return
            if key=='whole-motion':
                log.write(f'\n### {stamp()} · Continue a moving, unopposed final-wall approach\n\nJob {job} on all 20 development starts with the same participant. Preserve the wrist and linkage checks. If 11 public observations show continuing forward travel without finger deflection, reject the tentative hold. Keep the original time, descent and pressure bounds. Stop correcting when load appears. Check actual activations, wall credit, replacement and closure against 101674 and 102702. Up to {slots} GPUs, two independent episodes per GPU.\n')
                return
            if key=='whole-verified':
                log.write(f'\n### {stamp()} · Corroborate pad load and reduce stored wrist offset\n\nJob {job} repeats all 20 development starts from initial reset. The candidate adds joint corroboration before an optional last-wall retry and horizontal relief after support. The ten array members each run two isolated sessions. Same policy for all 20. Compare to 101674 and 102642 by matching each initial position. Track actual changes and every failure. No score, seed, arm number or previous trajectory in the participant. Up to {slots} GPUs.\n')
                return
            if key=='whole-support':
                log.write(f'\n### {stamp()} · Load-aware retries and placement test\n\nJob {job} runs all 20 prior development starts, with a single fixed profile. Keep the early downward motion. Require a weak measured wrist response for re-entry and align while clear. Release a sustained far-wall load before pressure trips. If the first near-wall contact slipped, preserve the angle after load on a second press and ignore slides that start too late. Check nominal fixture height and withdrawal on replacement. Measure actual activations. Compare to 101674 by start, including every stop. Two isolated simulator and participant processes per GPU. Up to {slots} GPUs.\n')
                return
            if key in ('whole-sensing','whole-stroke'):
                msg=('Early expert descent only' if key=='whole-stroke' else
                     'A small expert-derived downward stroke, measured wrist deflection with one lower retry after complete withdrawal, delayed floor load, a single wall slip retry and bounded release correction')
                log.write(f'\n### {stamp()} · Complete participant {name}\n\nJob {job} on all 20 prior development starts. {msg}. Same fixed inference profile and horizon for every start. Compare to coordinated 101674 including all stops. No learning updates and no mixed control arms. Up to {slots} GPUs.\n')
                return
            log.write(f'\n### {stamp()} · Hybrid {name}\n\nJob {job}, {len(plan)} development reset trials using up to {slots} GPUs under the approved account cap of ten. Learned skills with explicit progress and feedback logic. Keep this track separate from GR00T-only and assisted evidence. [Plan]({(root/"plan.json").resolve()})\n')
if __name__=='__main__':
    from collections import defaultdict
    submit(*sys.argv[1:3],*map(int,sys.argv[3:5]),*sys.argv[5:])
