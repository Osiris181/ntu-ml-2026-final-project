"""Stage 11 entry point. Full literature runs execute on the Linux server."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--phase",choices=("A","B","all"),help="Remote Stage 11 v1 experiments")
    group.add_argument("--part4",action="store_true")
    group.add_argument("--literature-a",action="store_true",help="Earlier literature-only run")
    parser.add_argument("--n-jobs",type=int,default=8,help="CPU threads per remote sklearn RF")
    args = parser.parse_args()
    if args.n_jobs<1:
        parser.error("--n-jobs must be positive")
    if args.phase:
        from members.jianxuan.stage11.remote_run import main as run_remote
        return run_remote(args.phase,args.n_jobs)
    if args.part4 or args.literature_a:
        from members.jianxuan.stage11.guard import run
        raise SystemExit(run("part4.run" if args.part4 else "literature.pipeline"))
    from members.jianxuan.stage11.part4.legacy_evaluate_all import main as legacy_main
    legacy_main()


if __name__=="__main__":
    main()
