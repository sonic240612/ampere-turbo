#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub struct WindowsJob {
        handle: HANDLE,
    }

    // Win32 Job Object handle is safe to share across threads for AssignProcessToJobObject.
    unsafe impl Send for WindowsJob {}
    unsafe impl Sync for WindowsJob {}

    impl WindowsJob {
        pub fn new_kill_on_close() -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self { handle: job })
            }
        }

        pub fn assign_raw_handle(&self, proc_handle: *mut c_void) -> bool {
            if proc_handle.is_null() {
                return false;
            }
            unsafe { AssignProcessToJobObject(self.handle, proc_handle as HANDLE) != 0 }
        }
    }

    impl Drop for WindowsJob {
        fn drop(&mut self) {
            unsafe {
                if !self.handle.is_null() {
                    CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::ffi::c_void;

    pub struct WindowsJob;

    impl WindowsJob {
        pub fn new_kill_on_close() -> Option<Self> {
            Some(Self)
        }
        pub fn assign_raw_handle(&self, _proc_handle: *mut c_void) -> bool {
            true
        }
    }
}

pub use imp::WindowsJob;
