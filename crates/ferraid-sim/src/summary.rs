//! Declarative macro for fuzz summary structs with automatic `AddAssign` and
//! labeled `Display` formatting so no counter can be silently omitted from
//! summary output.

#[doc(hidden)]
#[macro_export]
macro_rules! __fuzz_summary_combine {
    ($self_field:expr, $rhs_field:expr) => {
        $self_field += $rhs_field;
    };
    ($self_field:expr, $rhs_field:expr, max) => {
        $self_field = $self_field.max($rhs_field);
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __fuzz_summary_label {
    ($field:ident) => {
        stringify!($field)
    };
    ($field:ident, $label:expr) => {
        $label
    };
}

/// Define a fuzz summary counter struct deriving `Debug, Default, Clone, Copy`,
/// implementing `std::ops::AddAssign` (`+=` by default, or `max` via `[max]`),
/// and implementing `std::fmt::Display` with labeled entries for every field.
///
/// Optional `@section "name" { ... }` blocks group counters onto indented
/// follow-up lines in `Display` output while keeping all fields flat on the
/// struct.
#[macro_export]
macro_rules! define_fuzz_summary {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field:ident : $ty:ty
                    $([ $op:ident ])?
                    $(=> $label:expr)?
                ,
            )*
            $(
                @section $section:literal {
                    $(
                        $(#[$sec_field_meta:meta])*
                        $sec_field_vis:vis $sec_field:ident : $sec_ty:ty
                            $([ $sec_op:ident ])?
                            $(=> $sec_label:expr)?
                        ,
                    )*
                }
            )*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Default, Clone, Copy)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $field_vis $field: $ty,
            )*
            $(
                $(
                    $(#[$sec_field_meta])*
                    $sec_field_vis $sec_field: $sec_ty,
                )*
            )*
        }

        impl ::std::ops::AddAssign for $name {
            fn add_assign(&mut self, rhs: Self) {
                $(
                    $crate::__fuzz_summary_combine!(self.$field, rhs.$field $(, $op)?);
                )*
                $(
                    $(
                        $crate::__fuzz_summary_combine!(
                            self.$sec_field,
                            rhs.$sec_field $(, $sec_op)?
                        );
                    )*
                )*
            }
        }

        impl $name {
            /// Format all summary counters with labels into `f`.
            #[allow(unused_assignments)]
            pub fn fmt_summary(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                let mut first = true;
                $(
                    if !first {
                        f.write_str(", ")?;
                    }
                    first = false;
                    write!(
                        f,
                        "{} {}",
                        $crate::__fuzz_summary_label!($field $(, $label)?),
                        self.$field
                    )?;
                )*
                let _ = first;
                $(
                    write!(f, "\n  {} — ", $section)?;
                    let mut sec_first = true;
                    $(
                        if !sec_first {
                            f.write_str(", ")?;
                        }
                        sec_first = false;
                        write!(
                            f,
                            "{} {}",
                            $crate::__fuzz_summary_label!($sec_field $(, $sec_label)?),
                            self.$sec_field
                        )?;
                    )*
                    let _ = sec_first;
                )*
                Ok(())
            }
        }

        impl ::std::fmt::Display for $name {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                self.fmt_summary(f)
            }
        }
    };
}

#[cfg(test)]
mod tests {
    define_fuzz_summary! {
        struct SampleSummary {
            pub count: u32 => "count",
            pub peak: usize [max] => "peak",
            @section "extra" {
                pub hits: u64 => "hits",
            }
        }
    }

    #[test]
    fn add_assign_and_display_cover_sum_max_and_sections() {
        let mut a = SampleSummary {
            count: 2,
            peak: 8,
            hits: 3,
        };
        a += SampleSummary {
            count: 5,
            peak: 4,
            hits: 7,
        };
        assert_eq!(a.count, 7);
        assert_eq!(a.peak, 8);
        assert_eq!(a.hits, 10);
        assert_eq!(a.to_string(), "count 7, peak 8\n  extra — hits 10");
    }

    #[test]
    fn fuzz_summary_display_includes_phases() {
        let s = crate::fuzz::FuzzSummary {
            phases: 42,
            ..Default::default()
        };
        assert!(s.to_string().contains("phases 42"), "got: {s}");
    }
}
