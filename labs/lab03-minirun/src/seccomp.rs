use anyhow::{anyhow, Context, Result};
use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};
use std::collections::BTreeMap;

/// Map common syscall names to Linux x86_64/aarch64 syscall numbers.
pub fn resolve_syscall_number(name: &str) -> Result<i64> {
    let nr = match name {
        "reboot" => libc::SYS_reboot,
        "mount" => libc::SYS_mount,
        "umount2" => libc::SYS_umount2,
        "ptrace" => libc::SYS_ptrace,
        "kexec_load" => libc::SYS_kexec_load,
        "init_module" => libc::SYS_init_module,
        "finit_module" => libc::SYS_finit_module,
        "delete_module" => libc::SYS_delete_module,
        "swapon" => libc::SYS_swapon,
        "swapoff" => libc::SYS_swapoff,
        "sethostname" => libc::SYS_sethostname,
        "bpf" => libc::SYS_bpf,
        other => return Err(anyhow!("unsupported syscall name in deny-list: {other}")),
    };
    Ok(nr)
}

fn current_arch() -> TargetArch {
    #[cfg(target_arch = "x86_64")]
    {
        TargetArch::x86_64
    }
    #[cfg(target_arch = "aarch64")]
    {
        TargetArch::aarch64
    }
}

/// Build a compiled BPF deny-list program returning `EPERM` on blocked syscalls.
pub fn compile_denylist(blocked_syscalls: &[String]) -> Result<BpfProgram> {
    let mut rules: BTreeMap<i64, Vec<seccompiler::SeccompRule>> = BTreeMap::new();
    for name in blocked_syscalls {
        let nr = resolve_syscall_number(name)?;
        // Empty rule vector = unconditionally match this syscall number.
        rules.insert(nr, vec![]);
    }

    let filter = SeccompFilter::new(
        rules,
        // Default action: allow all other syscalls.
        SeccompAction::Allow,
        // Match action: deterministically return EPERM without killing supervisor.
        SeccompAction::Errno(libc::EPERM as u32),
        current_arch(),
    )
    .context("building SeccompFilter")?;

    let bpf: BpfProgram = filter.try_into().context("compiling seccomp BPF program")?;
    Ok(bpf)
}

/// Install `PR_SET_NO_NEW_PRIVS` and apply the seccomp BPF deny-list immediately before `execvp`.
pub fn apply_seccomp_denylist(blocked_syscalls: &[String]) -> Result<()> {
    if blocked_syscalls.is_empty() {
        return Ok(());
    }

    let bpf = compile_denylist(blocked_syscalls)?;

    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(anyhow!(
            "prctl(PR_SET_NO_NEW_PRIVS) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    seccompiler::apply_filter(&bpf).context("applying seccomp BPF filter")?;
    Ok(())
}
