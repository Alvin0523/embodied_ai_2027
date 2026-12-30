from mv_eval import trial,sys,Path
R=Path('out/recheck')
if __name__=='__main__':trial(int(sys.argv[1]),R/'conditions.json',R/'pickup')
