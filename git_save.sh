#!/usr/bin/env bash
# =====================================================================
# DNO 项目 Git 保存 / 推送脚本
#
# 流程：git add -A -> git commit -> git push -u <remote> <当前分支>
# 提交前请确保当前代码已经编译/测试通过。
# =====================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

usage() {
    cat <<'EOF'
用法: ./git_save.sh [选项] [提交说明]

将当前项目的全部改动加入暂存区、提交并推送到远端同名分支。

选项:
  -m, --message <说明>   指定提交说明（也可直接作为位置参数传入）
  -n, --dry-run          只显示当前改动和提交说明，不执行 add/commit/push
  --remote <名称>        指定远端名称（默认 origin）
  -h, --help             显示本帮助

未提供提交说明时使用 "备份: YYYY-MM-DD HH:MM:SS"。
脚本不会自动编译或运行测试，提交前请先确认代码状态。
EOF
}

dry_run=0
remote=origin
msg=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--dry-run)
            dry_run=1
            shift
            ;;
        -m|--message)
            if [[ $# -lt 2 ]]; then
                echo "错误: $1 需要一个提交说明" >&2
                exit 1
            fi
            msg="$2"
            shift 2
            ;;
        --remote)
            if [[ $# -lt 2 ]]; then
                echo "错误: --remote 需要一个远端名称" >&2
                exit 1
            fi
            remote="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "错误: 未知选项 '$1'" >&2
            usage >&2
            exit 1
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -gt 0 ]]; then
    if [[ -n "$msg" ]]; then
        echo "错误: 提交说明只能指定一次" >&2
        exit 1
    fi
    msg="$*"
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "错误: $PROJECT_DIR 不是 Git 仓库" >&2
    exit 1
fi

if ! branch="$(git symbolic-ref --quiet --short HEAD)"; then
    echo "错误: 当前处于 detached HEAD 状态，无法确定推送分支" >&2
    exit 1
fi

if ! git remote get-url "$remote" >/dev/null 2>&1; then
    echo "错误: 未找到远端 '$remote'" >&2
    exit 1
fi

if [[ -z "$msg" ]]; then
    msg="备份: $(date '+%Y-%m-%d %H:%M:%S')"
fi

if [[ $dry_run -eq 1 ]]; then
    echo "===== 当前改动 ====="
    git status --short
    echo
    echo "===== 相对 HEAD 的改动统计 ====="
    if git rev-parse --verify HEAD >/dev/null 2>&1; then
        git diff HEAD --stat
    fi
    echo
    echo "提交说明: $msg"
    echo "远端: $remote"
    echo "分支: $branch"
    echo "预览模式：未执行 git add / git commit / git push。"
    exit 0
fi

if ! git config user.name >/dev/null 2>&1 || ! git config user.email >/dev/null 2>&1; then
    echo "错误: 尚未配置 Git 提交身份，请先执行:" >&2
    echo "  git config user.name  \"你的名字\"" >&2
    echo "  git config user.email \"你的邮箱\"" >&2
    exit 1
fi

echo "==> git add -A"
git add -A

if git diff --cached --quiet; then
    echo "没有需要提交的改动。"
else
    git diff --cached --stat
    echo "==> git commit -m \"$msg\""
    git commit -m "$msg"
fi

echo "==> git push -u $remote $branch"
if ! git push -u "$remote" "$branch"; then
    echo "错误: 推送失败，请检查网络、SSH/HTTPS 凭据和远端状态（必要时先 git pull --rebase）。" >&2
    exit 1
fi

echo "==> 完成"
git log -1 --oneline
git status -sb
