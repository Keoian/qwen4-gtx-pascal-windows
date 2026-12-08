// win_compat.cpp: the Windows side of win_compat.hpp (see its header comment for what each call stands for and
// what it gives up). Compiled only on Windows; on POSIX every fnx_* is inline in the header.
#include "win_compat.hpp"

#if defined(_WIN32)

#include <cstdlib>

namespace fnx {
namespace {

// UTF-8 to UTF-16 for the Win32 file calls (the engine's paths arrive as bytes; a model under a name with
// non-ASCII characters must open like any other Windows program's)
HANDLE to_handle(const std::string& path, DWORD share, DWORD creation, DWORD flags) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), (int) path.size(), nullptr, 0);
    if (n <= 0) return INVALID_HANDLE_VALUE;
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), (int) path.size(), w.data(), n);
    return CreateFileW(w.c_str(), GENERIC_READ, share, nullptr, creation, flags | FILE_ATTRIBUTE_NORMAL, nullptr);
}

void set_errno_from_last() {
    const DWORD e = GetLastError();
    errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT : EIO;
}

}  // namespace

fnx_file fnx_open(const std::string& path) {
    const HANDLE h = to_handle(path, FILE_SHARE_READ, OPEN_EXISTING, 0);
    if (h == INVALID_HANDLE_VALUE) {
        set_errno_from_last();
        return fnx_file_bad();
    }
    return (intptr_t) h;
}

bool fnx_open_direct(const std::string& path, fnx_file& f) {
    // Windows' unbuffered I/O needs sector-sized offsets and lengths; the Stager's last piece of a file is not
    // (and its buffers are not sector-aligned), so there is no O_DIRECT here: refuse, as a file system without
    // O_DIRECT does on Linux, and the Stager reads through the page cache
    f = fnx_file_bad();
    (void) path;
    return false;
}

void fnx_close(fnx_file f) {
    if (fnx_file_ok(f)) CloseHandle((HANDLE) f);
}

bool fnx_fstat(fnx_file f, fnx_stat& st) {
    if (!fnx_file_ok(f)) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx((HANDLE) f, &sz)) {
        set_errno_from_last();
        return false;
    }
    st.size = (unsigned long long) sz.QuadPart;
    return true;
}

bool fnx_fstat_file(std::FILE* f, fnx_stat& st) {
    const int fd = _fileno(f);
    if (fd == -1) return false;
    const intptr_t osf = _get_osfhandle(fd);
    if (osf == -1) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx((HANDLE) osf, &sz)) {
        set_errno_from_last();
        return false;
    }
    st.size = (unsigned long long) sz.QuadPart;
    return true;
}

ssize_t fnx_pread(fnx_file f, void* buf, size_t n, unsigned long long off) {
    if (!fnx_file_ok(f)) {
        errno = EBADF;
        return -1;
    }
    OVERLAPPED ovl = {};
    ovl.Offset = (DWORD) off;
    ovl.OffsetHigh = (DWORD) (off >> 32);
    DWORD got = 0;
    // a synchronous read with an explicit offset: several reader threads on one handle, as pread allows
    if (!ReadFile((HANDLE) f, buf, (DWORD) n, &got, &ovl)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF || e == ERROR_BROKEN_PIPE) return 0;
        errno = EIO;
        return -1;
    }
    return (ssize_t) got;
}

bool fnx_map_file(fnx_file f, size_t size, fnx_map& m) {
    if (!fnx_file_ok(f) || size == 0) {
        if (!fnx_file_ok(f)) errno = EBADF;
        return false;
    }
    const HANDLE map = CreateFileMappingW((HANDLE) f, nullptr, PAGE_READONLY,
                                          (DWORD) (size >> 32), (DWORD) size, nullptr);
    if (map == INVALID_HANDLE_VALUE) {
        set_errno_from_last();
        return false;
    }
    void* base = MapViewOfFile(map, FILE_MAP_READ, 0, 0, (SIZE_T) size);
    if (!base) {
        CloseHandle(map);
        set_errno_from_last();
        return false;
    }
    m.base = base;
    m.size = size;
    m.handle = map;
    return true;
}

void fnx_unmap(fnx_map& m) {
    if (m.base) UnmapViewOfFile(m.base);
    if (m.handle) CloseHandle((HANDLE) m.handle);
    m.base = nullptr;
    m.handle = nullptr;
}

void* fnx_alloc_anon(size_t n) {
    if (n == 0) n = 1;
    void* p = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) {
        set_errno_from_last();
        return nullptr;
    }
    return p;
}

void fnx_free_anon(void* p, size_t n) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
    (void) n;
}

int fnx_memalign(void** p, size_t align, size_t n) {
    if (align < 16) align = 16;   // _aligned_malloc's minimum
    *p = _aligned_malloc(n, align);
    if (*p) return 0;
    errno = ENOMEM;
    return ENOMEM;
}

void fnx_aligned_free(void* p) { _aligned_free(p); }

void fnx_madvise_willneed(void*, size_t) {}
void fnx_madvise_nohugepage(void*, size_t) {}
int fnx_madvise_dontneed(void*, size_t) { return -1; }   // nothing freed: the loader's count stays honest
void fnx_madvise_random(void*, size_t) {}

void fnx_fadvise_dontneed(fnx_file, unsigned long long, unsigned long long) {}

bool fnx_mincore(const void* addr, size_t len, unsigned char* vec) {
    // no cheap residency query on Windows: every page answers "not cached", so the Stager reads each piece
    // through a plain (page-cache) handle — the same bytes, and the system cache decides what stays
    (void) addr;
    std::memset(vec, 0, (len + 4095) / 4096);
    return true;
}

void fnx_ioprio_idle() {}

void fnx_heap_trim() {}

int fnx_setenv(const char* name, const char* value, int overwrite) {
    (void) overwrite;   // _putenv_s always replaces
    return _putenv_s(name, value) == 0 ? 0 : (errno = EINVAL, -1);
}

void fnx_unsetenv(const char* name) {
    // _putenv's documented deletion: "NAME=" with no value
    _putenv((std::string(name) + "=").c_str());
}

}  // namespace fnx

#endif
