//! Host-side capability admission for cooperative in-process tools.
//!
//! The trusted host binds each numeric resource ID to a specific object. A grant
//! covers exactly one operation on exactly one ID; there are no wildcard grants.
//! Each invocation reserves its call and declared work units before the host
//! callback starts. Failed or panicking callbacks are deliberately not refunded.
//! Units must be computed or checked by the host, never trusted from model text.
//!
//! This is not an OS sandbox: callbacks are trusted code. No file path resolution,
//! process spawning, network access, or automatic interception is provided.

use std::{error::Error, fmt};

/// Upper bound on the number of grants in one task.
pub const MAX_GRANTS: usize = 32;

/// Distinct operations that a host may explicitly delegate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Capability {
    Generate,
    Verify,
    ReadMemory,
    WriteMemory,
}

/// Opaque host-assigned ID, not a path or network address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceId(pub u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Scope {
    pub capability: Capability,
    pub resource: ResourceId,
}

/// Calls and units are total remaining budgets. Per-call cap is an additional limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Allowance {
    pub calls: u32,
    pub units: u64,
    pub max_units_per_call: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Grant {
    pub scope: Scope,
    pub allowance: Allowance,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PermissionError {
    TooManyGrants,
    DuplicateScope,
    NotGranted,
    CallLimit,
    PerCallLimit,
    UnitLimit,
    WideningDenied,
}

impl fmt::Display for PermissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "capability admission: {self:?}")
    }
}

impl Error for PermissionError {}

/// Non-cloneable live task budget. Default is deny-all.
#[derive(Debug, Default)]
pub struct TaskPermissions {
    grants: Vec<Grant>,
}

impl TaskPermissions {
    /// Construct a fresh task from trusted host grants. Duplicate scopes are errors.
    pub fn from_grants(grants: &[Grant]) -> Result<Self, PermissionError> {
        if grants.len() > MAX_GRANTS {
            return Err(PermissionError::TooManyGrants);
        }
        for (i, grant) in grants.iter().enumerate() {
            if grants[..i].iter().any(|g| g.scope == grant.scope) {
                return Err(PermissionError::DuplicateScope);
            }
        }
        Ok(Self {
            grants: grants.to_vec(),
        })
    }

    pub fn remaining(&self, scope: Scope) -> Option<Allowance> {
        self.grants
            .iter()
            .find(|g| g.scope == scope)
            .map(|g| g.allowance)
    }

    /// Further restrict a live grant. Cannot create a grant or restore spent budget.
    pub fn restrict(&mut self, scope: Scope, limit: Allowance) -> Result<(), PermissionError> {
        let grant = self
            .grants
            .iter_mut()
            .find(|g| g.scope == scope)
            .ok_or(PermissionError::NotGranted)?;
        let current = grant.allowance;
        if limit.calls > current.calls
            || limit.units > current.units
            || limit.max_units_per_call > current.max_units_per_call
        {
            return Err(PermissionError::WideningDenied);
        }
        grant.allowance = limit;
        Ok(())
    }

    /// Run a trusted callback only after checking and reserving all resources.
    ///
    /// Denials have no side effects on the budget. The callback must enforce the
    /// declared units (e.g. pass its token limit to the underlying generator).
    pub fn invoke<T>(
        &mut self,
        scope: Scope,
        units: u64,
        callback: impl FnOnce() -> T,
    ) -> Result<T, PermissionError> {
        let grant = self
            .grants
            .iter_mut()
            .find(|g| g.scope == scope)
            .ok_or(PermissionError::NotGranted)?;
        let budget = &mut grant.allowance;
        if budget.calls == 0 {
            return Err(PermissionError::CallLimit);
        }
        if units > budget.max_units_per_call {
            return Err(PermissionError::PerCallLimit);
        }
        if units > budget.units {
            return Err(PermissionError::UnitLimit);
        }
        budget.calls -= 1;
        budget.units -= units;
        Ok(callback())
    }
}
