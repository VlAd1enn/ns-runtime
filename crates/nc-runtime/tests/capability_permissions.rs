use nc_runtime::permissions::{
    Allowance, Capability, Grant, MAX_GRANTS, PermissionError as E, ResourceId, Scope,
    TaskPermissions,
};

fn scope(capability: Capability, id: u32) -> Scope {
    Scope {
        capability,
        resource: ResourceId(id),
    }
}

fn grant(scope: Scope) -> Grant {
    Grant {
        scope,
        allowance: Allowance {
            calls: 2,
            units: 7,
            max_units_per_call: 5,
        },
    }
}

#[test]
fn denies_unlisted_operation_or_resource_without_invoking_host() {
    let read = scope(Capability::ReadMemory, 2);
    assert_eq!(
        TaskPermissions::default().invoke(read, 0, || panic!("not authorized")),
        Err::<(), _>(E::NotGranted)
    );
    let mut t = TaskPermissions::from_grants(&[grant(read)]).unwrap();
    for other in [
        scope(Capability::WriteMemory, 2),
        scope(Capability::ReadMemory, 3),
    ] {
        assert_eq!(
            t.invoke(other, 1, || panic!("not authorized")),
            Err::<(), _>(E::NotGranted)
        );
    }
    assert_eq!(t.remaining(read), Some(grant(read).allowance));
}

#[test]
fn checks_all_limits_before_charge_but_keeps_charge_on_callback_failure() {
    let s = scope(Capability::Generate, 0);
    let mut t = TaskPermissions::from_grants(&[grant(s)]).unwrap();
    assert_eq!(t.invoke(s, u64::MAX, || ()), Err(E::PerCallLimit));
    assert_eq!(t.remaining(s), Some(grant(s).allowance));
    assert_eq!(
        t.invoke(s, 5, || Err::<(), _>("model error")),
        Ok(Err("model error"))
    );
    assert_eq!(t.invoke(s, 3, || ()), Err(E::UnitLimit));
    assert_eq!(t.invoke(s, 2, || 42), Ok(42));
    assert_eq!(t.invoke(s, 0, || ()), Err(E::CallLimit));
}

#[test]
fn rejects_duplicate_or_oversized_policy() {
    let g = grant(scope(Capability::Verify, 3));
    assert_eq!(
        TaskPermissions::from_grants(&[g; 2]).unwrap_err(),
        E::DuplicateScope
    );
    assert_eq!(
        TaskPermissions::from_grants(&[g; MAX_GRANTS + 1]).unwrap_err(),
        E::TooManyGrants
    );
}

#[test]
fn restrict_cannot_replenish_spent_grants_or_add_new_ones() {
    let s = scope(Capability::Generate, 1);
    let mut t = TaskPermissions::from_grants(&[grant(s)]).unwrap();
    t.invoke(s, 2, || ()).unwrap();
    let remaining = t.remaining(s).unwrap();
    assert_eq!(t.restrict(s, grant(s).allowance), Err(E::WideningDenied));
    assert_eq!(t.remaining(s), Some(remaining));
    assert_eq!(
        t.restrict(scope(Capability::Generate, 2), remaining),
        Err(E::NotGranted)
    );
    t.restrict(
        s,
        Allowance {
            calls: 0,
            ..remaining
        },
    )
    .unwrap();
    assert_eq!(t.invoke(s, 0, || ()), Err(E::CallLimit));
}
