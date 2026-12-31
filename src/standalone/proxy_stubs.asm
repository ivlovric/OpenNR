; x64 proxy thunks: lazy-resolve real System32 export if called before DllMain (loader-order safe)
EXTERN OnrResolveProxyEarly:PROC
.data
EXTERN g_pfn_ApplyCompatResolutionQuirking:QWORD
EXTERN g_pfn_CompatString:QWORD
EXTERN g_pfn_CompatValue:QWORD
EXTERN g_pfn_DXGID3D10CreateDevice:QWORD
EXTERN g_pfn_DXGID3D10CreateLayeredDevice:QWORD
EXTERN g_pfn_DXGID3D10GetLayeredDeviceSize:QWORD
EXTERN g_pfn_DXGID3D10RegisterLayers:QWORD
EXTERN g_pfn_DXGIDeclareAdapterRemovalSupport:QWORD
EXTERN g_pfn_DXGIDumpJournal:QWORD
EXTERN g_pfn_DXGIGetDebugInterface1:QWORD
EXTERN g_pfn_DXGIReportAdapterConfiguration:QWORD
EXTERN g_pfn_PIXBeginCapture:QWORD
EXTERN g_pfn_PIXEndCapture:QWORD
EXTERN g_pfn_PIXGetCaptureState:QWORD
EXTERN g_pfn_SetAppCompatStringPointer:QWORD
EXTERN g_pfn_UpdateHMDEmulationStatus:QWORD
EXTERN g_pfn_GetFileVersionInfoA:QWORD
EXTERN g_pfn_GetFileVersionInfoByHandle:QWORD
EXTERN g_pfn_GetFileVersionInfoExA:QWORD
EXTERN g_pfn_GetFileVersionInfoExW:QWORD
EXTERN g_pfn_GetFileVersionInfoSizeA:QWORD
EXTERN g_pfn_GetFileVersionInfoSizeExA:QWORD
EXTERN g_pfn_GetFileVersionInfoSizeExW:QWORD
EXTERN g_pfn_GetFileVersionInfoSizeW:QWORD
EXTERN g_pfn_GetFileVersionInfoW:QWORD
EXTERN g_pfn_VerFindFileA:QWORD
EXTERN g_pfn_VerFindFileW:QWORD
EXTERN g_pfn_VerInstallFileA:QWORD
EXTERN g_pfn_VerInstallFileW:QWORD
EXTERN g_pfn_VerLanguageNameA:QWORD
EXTERN g_pfn_VerLanguageNameW:QWORD
EXTERN g_pfn_VerQueryValueA:QWORD
EXTERN g_pfn_VerQueryValueW:QWORD
EXTERN g_pfn_CloseDriver:QWORD
EXTERN g_pfn_DefDriverProc:QWORD
EXTERN g_pfn_DriverCallback:QWORD
EXTERN g_pfn_DrvGetModuleHandle:QWORD
EXTERN g_pfn_GetDriverModuleHandle:QWORD
EXTERN g_pfn_NotifyCallbackData:QWORD
EXTERN g_pfn_OpenDriver:QWORD
EXTERN g_pfn_PlaySound:QWORD
EXTERN g_pfn_PlaySoundA:QWORD
EXTERN g_pfn_PlaySoundW:QWORD
EXTERN g_pfn_SendDriverMessage:QWORD
EXTERN g_pfn_WOW32DriverCallback:QWORD
EXTERN g_pfn_WOW32ResolveMultiMediaHandle:QWORD
EXTERN g_pfn_WOWAppExit:QWORD
EXTERN g_pfn_aux32Message:QWORD
EXTERN g_pfn_auxGetDevCapsA:QWORD
EXTERN g_pfn_auxGetDevCapsW:QWORD
EXTERN g_pfn_auxGetNumDevs:QWORD
EXTERN g_pfn_auxGetVolume:QWORD
EXTERN g_pfn_auxOutMessage:QWORD
EXTERN g_pfn_auxSetVolume:QWORD
EXTERN g_pfn_joy32Message:QWORD
EXTERN g_pfn_joyConfigChanged:QWORD
EXTERN g_pfn_joyGetDevCapsA:QWORD
EXTERN g_pfn_joyGetDevCapsW:QWORD
EXTERN g_pfn_joyGetNumDevs:QWORD
EXTERN g_pfn_joyGetPos:QWORD
EXTERN g_pfn_joyGetPosEx:QWORD
EXTERN g_pfn_joyGetThreshold:QWORD
EXTERN g_pfn_joyReleaseCapture:QWORD
EXTERN g_pfn_joySetCapture:QWORD
EXTERN g_pfn_joySetThreshold:QWORD
EXTERN g_pfn_mci32Message:QWORD
EXTERN g_pfn_mciDriverNotify:QWORD
EXTERN g_pfn_mciDriverYield:QWORD
EXTERN g_pfn_mciExecute:QWORD
EXTERN g_pfn_mciFreeCommandResource:QWORD
EXTERN g_pfn_mciGetCreatorTask:QWORD
EXTERN g_pfn_mciGetDeviceIDA:QWORD
EXTERN g_pfn_mciGetDeviceIDFromElementIDA:QWORD
EXTERN g_pfn_mciGetDeviceIDFromElementIDW:QWORD
EXTERN g_pfn_mciGetDeviceIDW:QWORD
EXTERN g_pfn_mciGetDriverData:QWORD
EXTERN g_pfn_mciGetErrorStringA:QWORD
EXTERN g_pfn_mciGetErrorStringW:QWORD
EXTERN g_pfn_mciGetYieldProc:QWORD
EXTERN g_pfn_mciLoadCommandResource:QWORD
EXTERN g_pfn_mciSendCommandA:QWORD
EXTERN g_pfn_mciSendCommandW:QWORD
EXTERN g_pfn_mciSendStringA:QWORD
EXTERN g_pfn_mciSendStringW:QWORD
EXTERN g_pfn_mciSetDriverData:QWORD
EXTERN g_pfn_mciSetYieldProc:QWORD
EXTERN g_pfn_mid32Message:QWORD
EXTERN g_pfn_midiConnect:QWORD
EXTERN g_pfn_midiDisconnect:QWORD
EXTERN g_pfn_midiInAddBuffer:QWORD
EXTERN g_pfn_midiInClose:QWORD
EXTERN g_pfn_midiInGetDevCapsA:QWORD
EXTERN g_pfn_midiInGetDevCapsW:QWORD
EXTERN g_pfn_midiInGetErrorTextA:QWORD
EXTERN g_pfn_midiInGetErrorTextW:QWORD
EXTERN g_pfn_midiInGetID:QWORD
EXTERN g_pfn_midiInGetNumDevs:QWORD
EXTERN g_pfn_midiInMessage:QWORD
EXTERN g_pfn_midiInOpen:QWORD
EXTERN g_pfn_midiInPrepareHeader:QWORD
EXTERN g_pfn_midiInReset:QWORD
EXTERN g_pfn_midiInStart:QWORD
EXTERN g_pfn_midiInStop:QWORD
EXTERN g_pfn_midiInUnprepareHeader:QWORD
EXTERN g_pfn_midiOutCacheDrumPatches:QWORD
EXTERN g_pfn_midiOutCachePatches:QWORD
EXTERN g_pfn_midiOutClose:QWORD
EXTERN g_pfn_midiOutGetDevCapsA:QWORD
EXTERN g_pfn_midiOutGetDevCapsW:QWORD
EXTERN g_pfn_midiOutGetErrorTextA:QWORD
EXTERN g_pfn_midiOutGetErrorTextW:QWORD
EXTERN g_pfn_midiOutGetID:QWORD
EXTERN g_pfn_midiOutGetNumDevs:QWORD
EXTERN g_pfn_midiOutGetVolume:QWORD
EXTERN g_pfn_midiOutLongMsg:QWORD
EXTERN g_pfn_midiOutMessage:QWORD
EXTERN g_pfn_midiOutOpen:QWORD
EXTERN g_pfn_midiOutPrepareHeader:QWORD
EXTERN g_pfn_midiOutReset:QWORD
EXTERN g_pfn_midiOutSetVolume:QWORD
EXTERN g_pfn_midiOutShortMsg:QWORD
EXTERN g_pfn_midiOutUnprepareHeader:QWORD
EXTERN g_pfn_midiStreamClose:QWORD
EXTERN g_pfn_midiStreamOpen:QWORD
EXTERN g_pfn_midiStreamOut:QWORD
EXTERN g_pfn_midiStreamPause:QWORD
EXTERN g_pfn_midiStreamPosition:QWORD
EXTERN g_pfn_midiStreamProperty:QWORD
EXTERN g_pfn_midiStreamRestart:QWORD
EXTERN g_pfn_midiStreamStop:QWORD
EXTERN g_pfn_mixerClose:QWORD
EXTERN g_pfn_mixerGetControlDetailsA:QWORD
EXTERN g_pfn_mixerGetControlDetailsW:QWORD
EXTERN g_pfn_mixerGetDevCapsA:QWORD
EXTERN g_pfn_mixerGetDevCapsW:QWORD
EXTERN g_pfn_mixerGetID:QWORD
EXTERN g_pfn_mixerGetLineControlsA:QWORD
EXTERN g_pfn_mixerGetLineControlsW:QWORD
EXTERN g_pfn_mixerGetLineInfoA:QWORD
EXTERN g_pfn_mixerGetLineInfoW:QWORD
EXTERN g_pfn_mixerGetNumDevs:QWORD
EXTERN g_pfn_mixerMessage:QWORD
EXTERN g_pfn_mixerOpen:QWORD
EXTERN g_pfn_mixerSetControlDetails:QWORD
EXTERN g_pfn_mmDrvInstall:QWORD
EXTERN g_pfn_mmGetCurrentTask:QWORD
EXTERN g_pfn_mmTaskBlock:QWORD
EXTERN g_pfn_mmTaskCreate:QWORD
EXTERN g_pfn_mmTaskSignal:QWORD
EXTERN g_pfn_mmTaskYield:QWORD
EXTERN g_pfn_mmioAdvance:QWORD
EXTERN g_pfn_mmioAscend:QWORD
EXTERN g_pfn_mmioClose:QWORD
EXTERN g_pfn_mmioCreateChunk:QWORD
EXTERN g_pfn_mmioDescend:QWORD
EXTERN g_pfn_mmioFlush:QWORD
EXTERN g_pfn_mmioGetInfo:QWORD
EXTERN g_pfn_mmioInstallIOProcA:QWORD
EXTERN g_pfn_mmioInstallIOProcW:QWORD
EXTERN g_pfn_mmioOpenA:QWORD
EXTERN g_pfn_mmioOpenW:QWORD
EXTERN g_pfn_mmioRead:QWORD
EXTERN g_pfn_mmioRenameA:QWORD
EXTERN g_pfn_mmioRenameW:QWORD
EXTERN g_pfn_mmioSeek:QWORD
EXTERN g_pfn_mmioSendMessage:QWORD
EXTERN g_pfn_mmioSetBuffer:QWORD
EXTERN g_pfn_mmioSetInfo:QWORD
EXTERN g_pfn_mmioStringToFOURCCA:QWORD
EXTERN g_pfn_mmioStringToFOURCCW:QWORD
EXTERN g_pfn_mmioWrite:QWORD
EXTERN g_pfn_mmsystemGetVersion:QWORD
EXTERN g_pfn_mod32Message:QWORD
EXTERN g_pfn_mxd32Message:QWORD
EXTERN g_pfn_sndPlaySoundA:QWORD
EXTERN g_pfn_sndPlaySoundW:QWORD
EXTERN g_pfn_tid32Message:QWORD
EXTERN g_pfn_timeBeginPeriod:QWORD
EXTERN g_pfn_timeEndPeriod:QWORD
EXTERN g_pfn_timeGetDevCaps:QWORD
EXTERN g_pfn_timeGetSystemTime:QWORD
EXTERN g_pfn_timeGetTime:QWORD
EXTERN g_pfn_timeKillEvent:QWORD
EXTERN g_pfn_timeSetEvent:QWORD
EXTERN g_pfn_waveInAddBuffer:QWORD
EXTERN g_pfn_waveInClose:QWORD
EXTERN g_pfn_waveInGetDevCapsA:QWORD
EXTERN g_pfn_waveInGetDevCapsW:QWORD
EXTERN g_pfn_waveInGetErrorTextA:QWORD
EXTERN g_pfn_waveInGetErrorTextW:QWORD
EXTERN g_pfn_waveInGetID:QWORD
EXTERN g_pfn_waveInGetNumDevs:QWORD
EXTERN g_pfn_waveInGetPosition:QWORD
EXTERN g_pfn_waveInMessage:QWORD
EXTERN g_pfn_waveInOpen:QWORD
EXTERN g_pfn_waveInPrepareHeader:QWORD
EXTERN g_pfn_waveInReset:QWORD
EXTERN g_pfn_waveInStart:QWORD
EXTERN g_pfn_waveInStop:QWORD
EXTERN g_pfn_waveInUnprepareHeader:QWORD
EXTERN g_pfn_waveOutBreakLoop:QWORD
EXTERN g_pfn_waveOutClose:QWORD
EXTERN g_pfn_waveOutGetDevCapsA:QWORD
EXTERN g_pfn_waveOutGetDevCapsW:QWORD
EXTERN g_pfn_waveOutGetErrorTextA:QWORD
EXTERN g_pfn_waveOutGetErrorTextW:QWORD
EXTERN g_pfn_waveOutGetID:QWORD
EXTERN g_pfn_waveOutGetNumDevs:QWORD
EXTERN g_pfn_waveOutGetPitch:QWORD
EXTERN g_pfn_waveOutGetPlaybackRate:QWORD
EXTERN g_pfn_waveOutGetPosition:QWORD
EXTERN g_pfn_waveOutGetVolume:QWORD
EXTERN g_pfn_waveOutMessage:QWORD
EXTERN g_pfn_waveOutOpen:QWORD
EXTERN g_pfn_waveOutPause:QWORD
EXTERN g_pfn_waveOutPrepareHeader:QWORD
EXTERN g_pfn_waveOutReset:QWORD
EXTERN g_pfn_waveOutRestart:QWORD
EXTERN g_pfn_waveOutSetPitch:QWORD
EXTERN g_pfn_waveOutSetPlaybackRate:QWORD
EXTERN g_pfn_waveOutSetVolume:QWORD
EXTERN g_pfn_waveOutUnprepareHeader:QWORD
EXTERN g_pfn_waveOutWrite:QWORD
EXTERN g_pfn_wid32Message:QWORD
EXTERN g_pfn_wod32Message:QWORD
.code
Thunk_ApplyCompatResolutionQuirking PROC
    mov rax, qword ptr [g_pfn_ApplyCompatResolutionQuirking]
    test rax, rax
    jnz L_ApplyCompatResolutionQuirking
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_ApplyCompatResolutionQuirking]
L_ApplyCompatResolutionQuirking:
    jmp rax
Thunk_ApplyCompatResolutionQuirking ENDP
Thunk_CompatString PROC
    mov rax, qword ptr [g_pfn_CompatString]
    test rax, rax
    jnz L_CompatString
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_CompatString]
L_CompatString:
    jmp rax
Thunk_CompatString ENDP
Thunk_CompatValue PROC
    mov rax, qword ptr [g_pfn_CompatValue]
    test rax, rax
    jnz L_CompatValue
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_CompatValue]
L_CompatValue:
    jmp rax
Thunk_CompatValue ENDP
Thunk_DXGID3D10CreateDevice PROC
    mov rax, qword ptr [g_pfn_DXGID3D10CreateDevice]
    test rax, rax
    jnz L_DXGID3D10CreateDevice
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGID3D10CreateDevice]
L_DXGID3D10CreateDevice:
    jmp rax
Thunk_DXGID3D10CreateDevice ENDP
Thunk_DXGID3D10CreateLayeredDevice PROC
    mov rax, qword ptr [g_pfn_DXGID3D10CreateLayeredDevice]
    test rax, rax
    jnz L_DXGID3D10CreateLayeredDevice
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGID3D10CreateLayeredDevice]
L_DXGID3D10CreateLayeredDevice:
    jmp rax
Thunk_DXGID3D10CreateLayeredDevice ENDP
Thunk_DXGID3D10GetLayeredDeviceSize PROC
    mov rax, qword ptr [g_pfn_DXGID3D10GetLayeredDeviceSize]
    test rax, rax
    jnz L_DXGID3D10GetLayeredDeviceSize
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGID3D10GetLayeredDeviceSize]
L_DXGID3D10GetLayeredDeviceSize:
    jmp rax
Thunk_DXGID3D10GetLayeredDeviceSize ENDP
Thunk_DXGID3D10RegisterLayers PROC
    mov rax, qword ptr [g_pfn_DXGID3D10RegisterLayers]
    test rax, rax
    jnz L_DXGID3D10RegisterLayers
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGID3D10RegisterLayers]
L_DXGID3D10RegisterLayers:
    jmp rax
Thunk_DXGID3D10RegisterLayers ENDP
Thunk_DXGIDeclareAdapterRemovalSupport PROC
    mov rax, qword ptr [g_pfn_DXGIDeclareAdapterRemovalSupport]
    test rax, rax
    jnz L_DXGIDeclareAdapterRemovalSupport
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGIDeclareAdapterRemovalSupport]
L_DXGIDeclareAdapterRemovalSupport:
    jmp rax
Thunk_DXGIDeclareAdapterRemovalSupport ENDP
Thunk_DXGIDumpJournal PROC
    mov rax, qword ptr [g_pfn_DXGIDumpJournal]
    test rax, rax
    jnz L_DXGIDumpJournal
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGIDumpJournal]
L_DXGIDumpJournal:
    jmp rax
Thunk_DXGIDumpJournal ENDP
Thunk_DXGIGetDebugInterface1 PROC
    mov rax, qword ptr [g_pfn_DXGIGetDebugInterface1]
    test rax, rax
    jnz L_DXGIGetDebugInterface1
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGIGetDebugInterface1]
L_DXGIGetDebugInterface1:
    jmp rax
Thunk_DXGIGetDebugInterface1 ENDP
Thunk_DXGIReportAdapterConfiguration PROC
    mov rax, qword ptr [g_pfn_DXGIReportAdapterConfiguration]
    test rax, rax
    jnz L_DXGIReportAdapterConfiguration
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DXGIReportAdapterConfiguration]
L_DXGIReportAdapterConfiguration:
    jmp rax
Thunk_DXGIReportAdapterConfiguration ENDP
Thunk_PIXBeginCapture PROC
    mov rax, qword ptr [g_pfn_PIXBeginCapture]
    test rax, rax
    jnz L_PIXBeginCapture
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PIXBeginCapture]
L_PIXBeginCapture:
    jmp rax
Thunk_PIXBeginCapture ENDP
Thunk_PIXEndCapture PROC
    mov rax, qword ptr [g_pfn_PIXEndCapture]
    test rax, rax
    jnz L_PIXEndCapture
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PIXEndCapture]
L_PIXEndCapture:
    jmp rax
Thunk_PIXEndCapture ENDP
Thunk_PIXGetCaptureState PROC
    mov rax, qword ptr [g_pfn_PIXGetCaptureState]
    test rax, rax
    jnz L_PIXGetCaptureState
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PIXGetCaptureState]
L_PIXGetCaptureState:
    jmp rax
Thunk_PIXGetCaptureState ENDP
Thunk_SetAppCompatStringPointer PROC
    mov rax, qword ptr [g_pfn_SetAppCompatStringPointer]
    test rax, rax
    jnz L_SetAppCompatStringPointer
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_SetAppCompatStringPointer]
L_SetAppCompatStringPointer:
    jmp rax
Thunk_SetAppCompatStringPointer ENDP
Thunk_UpdateHMDEmulationStatus PROC
    mov rax, qword ptr [g_pfn_UpdateHMDEmulationStatus]
    test rax, rax
    jnz L_UpdateHMDEmulationStatus
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_UpdateHMDEmulationStatus]
L_UpdateHMDEmulationStatus:
    jmp rax
Thunk_UpdateHMDEmulationStatus ENDP
Thunk_GetFileVersionInfoA PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoA]
    test rax, rax
    jnz L_GetFileVersionInfoA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoA]
L_GetFileVersionInfoA:
    jmp rax
Thunk_GetFileVersionInfoA ENDP
Thunk_GetFileVersionInfoByHandle PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoByHandle]
    test rax, rax
    jnz L_GetFileVersionInfoByHandle
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoByHandle]
L_GetFileVersionInfoByHandle:
    jmp rax
Thunk_GetFileVersionInfoByHandle ENDP
Thunk_GetFileVersionInfoExA PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoExA]
    test rax, rax
    jnz L_GetFileVersionInfoExA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoExA]
L_GetFileVersionInfoExA:
    jmp rax
Thunk_GetFileVersionInfoExA ENDP
Thunk_GetFileVersionInfoExW PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoExW]
    test rax, rax
    jnz L_GetFileVersionInfoExW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoExW]
L_GetFileVersionInfoExW:
    jmp rax
Thunk_GetFileVersionInfoExW ENDP
Thunk_GetFileVersionInfoSizeA PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeA]
    test rax, rax
    jnz L_GetFileVersionInfoSizeA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeA]
L_GetFileVersionInfoSizeA:
    jmp rax
Thunk_GetFileVersionInfoSizeA ENDP
Thunk_GetFileVersionInfoSizeExA PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeExA]
    test rax, rax
    jnz L_GetFileVersionInfoSizeExA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeExA]
L_GetFileVersionInfoSizeExA:
    jmp rax
Thunk_GetFileVersionInfoSizeExA ENDP
Thunk_GetFileVersionInfoSizeExW PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeExW]
    test rax, rax
    jnz L_GetFileVersionInfoSizeExW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeExW]
L_GetFileVersionInfoSizeExW:
    jmp rax
Thunk_GetFileVersionInfoSizeExW ENDP
Thunk_GetFileVersionInfoSizeW PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeW]
    test rax, rax
    jnz L_GetFileVersionInfoSizeW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoSizeW]
L_GetFileVersionInfoSizeW:
    jmp rax
Thunk_GetFileVersionInfoSizeW ENDP
Thunk_GetFileVersionInfoW PROC
    mov rax, qword ptr [g_pfn_GetFileVersionInfoW]
    test rax, rax
    jnz L_GetFileVersionInfoW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetFileVersionInfoW]
L_GetFileVersionInfoW:
    jmp rax
Thunk_GetFileVersionInfoW ENDP
Thunk_VerFindFileA PROC
    mov rax, qword ptr [g_pfn_VerFindFileA]
    test rax, rax
    jnz L_VerFindFileA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerFindFileA]
L_VerFindFileA:
    jmp rax
Thunk_VerFindFileA ENDP
Thunk_VerFindFileW PROC
    mov rax, qword ptr [g_pfn_VerFindFileW]
    test rax, rax
    jnz L_VerFindFileW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerFindFileW]
L_VerFindFileW:
    jmp rax
Thunk_VerFindFileW ENDP
Thunk_VerInstallFileA PROC
    mov rax, qword ptr [g_pfn_VerInstallFileA]
    test rax, rax
    jnz L_VerInstallFileA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerInstallFileA]
L_VerInstallFileA:
    jmp rax
Thunk_VerInstallFileA ENDP
Thunk_VerInstallFileW PROC
    mov rax, qword ptr [g_pfn_VerInstallFileW]
    test rax, rax
    jnz L_VerInstallFileW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerInstallFileW]
L_VerInstallFileW:
    jmp rax
Thunk_VerInstallFileW ENDP
Thunk_VerLanguageNameA PROC
    mov rax, qword ptr [g_pfn_VerLanguageNameA]
    test rax, rax
    jnz L_VerLanguageNameA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerLanguageNameA]
L_VerLanguageNameA:
    jmp rax
Thunk_VerLanguageNameA ENDP
Thunk_VerLanguageNameW PROC
    mov rax, qword ptr [g_pfn_VerLanguageNameW]
    test rax, rax
    jnz L_VerLanguageNameW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerLanguageNameW]
L_VerLanguageNameW:
    jmp rax
Thunk_VerLanguageNameW ENDP
Thunk_VerQueryValueA PROC
    mov rax, qword ptr [g_pfn_VerQueryValueA]
    test rax, rax
    jnz L_VerQueryValueA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerQueryValueA]
L_VerQueryValueA:
    jmp rax
Thunk_VerQueryValueA ENDP
Thunk_VerQueryValueW PROC
    mov rax, qword ptr [g_pfn_VerQueryValueW]
    test rax, rax
    jnz L_VerQueryValueW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_VerQueryValueW]
L_VerQueryValueW:
    jmp rax
Thunk_VerQueryValueW ENDP
Thunk_CloseDriver PROC
    mov rax, qword ptr [g_pfn_CloseDriver]
    test rax, rax
    jnz L_CloseDriver
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_CloseDriver]
L_CloseDriver:
    jmp rax
Thunk_CloseDriver ENDP
Thunk_DefDriverProc PROC
    mov rax, qword ptr [g_pfn_DefDriverProc]
    test rax, rax
    jnz L_DefDriverProc
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DefDriverProc]
L_DefDriverProc:
    jmp rax
Thunk_DefDriverProc ENDP
Thunk_DriverCallback PROC
    mov rax, qword ptr [g_pfn_DriverCallback]
    test rax, rax
    jnz L_DriverCallback
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DriverCallback]
L_DriverCallback:
    jmp rax
Thunk_DriverCallback ENDP
Thunk_DrvGetModuleHandle PROC
    mov rax, qword ptr [g_pfn_DrvGetModuleHandle]
    test rax, rax
    jnz L_DrvGetModuleHandle
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_DrvGetModuleHandle]
L_DrvGetModuleHandle:
    jmp rax
Thunk_DrvGetModuleHandle ENDP
Thunk_GetDriverModuleHandle PROC
    mov rax, qword ptr [g_pfn_GetDriverModuleHandle]
    test rax, rax
    jnz L_GetDriverModuleHandle
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_GetDriverModuleHandle]
L_GetDriverModuleHandle:
    jmp rax
Thunk_GetDriverModuleHandle ENDP
Thunk_NotifyCallbackData PROC
    mov rax, qword ptr [g_pfn_NotifyCallbackData]
    test rax, rax
    jnz L_NotifyCallbackData
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_NotifyCallbackData]
L_NotifyCallbackData:
    jmp rax
Thunk_NotifyCallbackData ENDP
Thunk_OpenDriver PROC
    mov rax, qword ptr [g_pfn_OpenDriver]
    test rax, rax
    jnz L_OpenDriver
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_OpenDriver]
L_OpenDriver:
    jmp rax
Thunk_OpenDriver ENDP
Thunk_PlaySound PROC
    mov rax, qword ptr [g_pfn_PlaySound]
    test rax, rax
    jnz L_PlaySound
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PlaySound]
L_PlaySound:
    jmp rax
Thunk_PlaySound ENDP
Thunk_PlaySoundA PROC
    mov rax, qword ptr [g_pfn_PlaySoundA]
    test rax, rax
    jnz L_PlaySoundA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PlaySoundA]
L_PlaySoundA:
    jmp rax
Thunk_PlaySoundA ENDP
Thunk_PlaySoundW PROC
    mov rax, qword ptr [g_pfn_PlaySoundW]
    test rax, rax
    jnz L_PlaySoundW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_PlaySoundW]
L_PlaySoundW:
    jmp rax
Thunk_PlaySoundW ENDP
Thunk_SendDriverMessage PROC
    mov rax, qword ptr [g_pfn_SendDriverMessage]
    test rax, rax
    jnz L_SendDriverMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_SendDriverMessage]
L_SendDriverMessage:
    jmp rax
Thunk_SendDriverMessage ENDP
Thunk_WOW32DriverCallback PROC
    mov rax, qword ptr [g_pfn_WOW32DriverCallback]
    test rax, rax
    jnz L_WOW32DriverCallback
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_WOW32DriverCallback]
L_WOW32DriverCallback:
    jmp rax
Thunk_WOW32DriverCallback ENDP
Thunk_WOW32ResolveMultiMediaHandle PROC
    mov rax, qword ptr [g_pfn_WOW32ResolveMultiMediaHandle]
    test rax, rax
    jnz L_WOW32ResolveMultiMediaHandle
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_WOW32ResolveMultiMediaHandle]
L_WOW32ResolveMultiMediaHandle:
    jmp rax
Thunk_WOW32ResolveMultiMediaHandle ENDP
Thunk_WOWAppExit PROC
    mov rax, qword ptr [g_pfn_WOWAppExit]
    test rax, rax
    jnz L_WOWAppExit
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_WOWAppExit]
L_WOWAppExit:
    jmp rax
Thunk_WOWAppExit ENDP
Thunk_aux32Message PROC
    mov rax, qword ptr [g_pfn_aux32Message]
    test rax, rax
    jnz L_aux32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_aux32Message]
L_aux32Message:
    jmp rax
Thunk_aux32Message ENDP
Thunk_auxGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_auxGetDevCapsA]
    test rax, rax
    jnz L_auxGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxGetDevCapsA]
L_auxGetDevCapsA:
    jmp rax
Thunk_auxGetDevCapsA ENDP
Thunk_auxGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_auxGetDevCapsW]
    test rax, rax
    jnz L_auxGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxGetDevCapsW]
L_auxGetDevCapsW:
    jmp rax
Thunk_auxGetDevCapsW ENDP
Thunk_auxGetNumDevs PROC
    mov rax, qword ptr [g_pfn_auxGetNumDevs]
    test rax, rax
    jnz L_auxGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxGetNumDevs]
L_auxGetNumDevs:
    jmp rax
Thunk_auxGetNumDevs ENDP
Thunk_auxGetVolume PROC
    mov rax, qword ptr [g_pfn_auxGetVolume]
    test rax, rax
    jnz L_auxGetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxGetVolume]
L_auxGetVolume:
    jmp rax
Thunk_auxGetVolume ENDP
Thunk_auxOutMessage PROC
    mov rax, qword ptr [g_pfn_auxOutMessage]
    test rax, rax
    jnz L_auxOutMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxOutMessage]
L_auxOutMessage:
    jmp rax
Thunk_auxOutMessage ENDP
Thunk_auxSetVolume PROC
    mov rax, qword ptr [g_pfn_auxSetVolume]
    test rax, rax
    jnz L_auxSetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_auxSetVolume]
L_auxSetVolume:
    jmp rax
Thunk_auxSetVolume ENDP
Thunk_joy32Message PROC
    mov rax, qword ptr [g_pfn_joy32Message]
    test rax, rax
    jnz L_joy32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joy32Message]
L_joy32Message:
    jmp rax
Thunk_joy32Message ENDP
Thunk_joyConfigChanged PROC
    mov rax, qword ptr [g_pfn_joyConfigChanged]
    test rax, rax
    jnz L_joyConfigChanged
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyConfigChanged]
L_joyConfigChanged:
    jmp rax
Thunk_joyConfigChanged ENDP
Thunk_joyGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_joyGetDevCapsA]
    test rax, rax
    jnz L_joyGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetDevCapsA]
L_joyGetDevCapsA:
    jmp rax
Thunk_joyGetDevCapsA ENDP
Thunk_joyGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_joyGetDevCapsW]
    test rax, rax
    jnz L_joyGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetDevCapsW]
L_joyGetDevCapsW:
    jmp rax
Thunk_joyGetDevCapsW ENDP
Thunk_joyGetNumDevs PROC
    mov rax, qword ptr [g_pfn_joyGetNumDevs]
    test rax, rax
    jnz L_joyGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetNumDevs]
L_joyGetNumDevs:
    jmp rax
Thunk_joyGetNumDevs ENDP
Thunk_joyGetPos PROC
    mov rax, qword ptr [g_pfn_joyGetPos]
    test rax, rax
    jnz L_joyGetPos
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetPos]
L_joyGetPos:
    jmp rax
Thunk_joyGetPos ENDP
Thunk_joyGetPosEx PROC
    mov rax, qword ptr [g_pfn_joyGetPosEx]
    test rax, rax
    jnz L_joyGetPosEx
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetPosEx]
L_joyGetPosEx:
    jmp rax
Thunk_joyGetPosEx ENDP
Thunk_joyGetThreshold PROC
    mov rax, qword ptr [g_pfn_joyGetThreshold]
    test rax, rax
    jnz L_joyGetThreshold
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyGetThreshold]
L_joyGetThreshold:
    jmp rax
Thunk_joyGetThreshold ENDP
Thunk_joyReleaseCapture PROC
    mov rax, qword ptr [g_pfn_joyReleaseCapture]
    test rax, rax
    jnz L_joyReleaseCapture
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joyReleaseCapture]
L_joyReleaseCapture:
    jmp rax
Thunk_joyReleaseCapture ENDP
Thunk_joySetCapture PROC
    mov rax, qword ptr [g_pfn_joySetCapture]
    test rax, rax
    jnz L_joySetCapture
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joySetCapture]
L_joySetCapture:
    jmp rax
Thunk_joySetCapture ENDP
Thunk_joySetThreshold PROC
    mov rax, qword ptr [g_pfn_joySetThreshold]
    test rax, rax
    jnz L_joySetThreshold
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_joySetThreshold]
L_joySetThreshold:
    jmp rax
Thunk_joySetThreshold ENDP
Thunk_mci32Message PROC
    mov rax, qword ptr [g_pfn_mci32Message]
    test rax, rax
    jnz L_mci32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mci32Message]
L_mci32Message:
    jmp rax
Thunk_mci32Message ENDP
Thunk_mciDriverNotify PROC
    mov rax, qword ptr [g_pfn_mciDriverNotify]
    test rax, rax
    jnz L_mciDriverNotify
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciDriverNotify]
L_mciDriverNotify:
    jmp rax
Thunk_mciDriverNotify ENDP
Thunk_mciDriverYield PROC
    mov rax, qword ptr [g_pfn_mciDriverYield]
    test rax, rax
    jnz L_mciDriverYield
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciDriverYield]
L_mciDriverYield:
    jmp rax
Thunk_mciDriverYield ENDP
Thunk_mciExecute PROC
    mov rax, qword ptr [g_pfn_mciExecute]
    test rax, rax
    jnz L_mciExecute
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciExecute]
L_mciExecute:
    jmp rax
Thunk_mciExecute ENDP
Thunk_mciFreeCommandResource PROC
    mov rax, qword ptr [g_pfn_mciFreeCommandResource]
    test rax, rax
    jnz L_mciFreeCommandResource
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciFreeCommandResource]
L_mciFreeCommandResource:
    jmp rax
Thunk_mciFreeCommandResource ENDP
Thunk_mciGetCreatorTask PROC
    mov rax, qword ptr [g_pfn_mciGetCreatorTask]
    test rax, rax
    jnz L_mciGetCreatorTask
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetCreatorTask]
L_mciGetCreatorTask:
    jmp rax
Thunk_mciGetCreatorTask ENDP
Thunk_mciGetDeviceIDA PROC
    mov rax, qword ptr [g_pfn_mciGetDeviceIDA]
    test rax, rax
    jnz L_mciGetDeviceIDA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetDeviceIDA]
L_mciGetDeviceIDA:
    jmp rax
Thunk_mciGetDeviceIDA ENDP
Thunk_mciGetDeviceIDFromElementIDA PROC
    mov rax, qword ptr [g_pfn_mciGetDeviceIDFromElementIDA]
    test rax, rax
    jnz L_mciGetDeviceIDFromElementIDA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetDeviceIDFromElementIDA]
L_mciGetDeviceIDFromElementIDA:
    jmp rax
Thunk_mciGetDeviceIDFromElementIDA ENDP
Thunk_mciGetDeviceIDFromElementIDW PROC
    mov rax, qword ptr [g_pfn_mciGetDeviceIDFromElementIDW]
    test rax, rax
    jnz L_mciGetDeviceIDFromElementIDW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetDeviceIDFromElementIDW]
L_mciGetDeviceIDFromElementIDW:
    jmp rax
Thunk_mciGetDeviceIDFromElementIDW ENDP
Thunk_mciGetDeviceIDW PROC
    mov rax, qword ptr [g_pfn_mciGetDeviceIDW]
    test rax, rax
    jnz L_mciGetDeviceIDW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetDeviceIDW]
L_mciGetDeviceIDW:
    jmp rax
Thunk_mciGetDeviceIDW ENDP
Thunk_mciGetDriverData PROC
    mov rax, qword ptr [g_pfn_mciGetDriverData]
    test rax, rax
    jnz L_mciGetDriverData
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetDriverData]
L_mciGetDriverData:
    jmp rax
Thunk_mciGetDriverData ENDP
Thunk_mciGetErrorStringA PROC
    mov rax, qword ptr [g_pfn_mciGetErrorStringA]
    test rax, rax
    jnz L_mciGetErrorStringA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetErrorStringA]
L_mciGetErrorStringA:
    jmp rax
Thunk_mciGetErrorStringA ENDP
Thunk_mciGetErrorStringW PROC
    mov rax, qword ptr [g_pfn_mciGetErrorStringW]
    test rax, rax
    jnz L_mciGetErrorStringW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetErrorStringW]
L_mciGetErrorStringW:
    jmp rax
Thunk_mciGetErrorStringW ENDP
Thunk_mciGetYieldProc PROC
    mov rax, qword ptr [g_pfn_mciGetYieldProc]
    test rax, rax
    jnz L_mciGetYieldProc
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciGetYieldProc]
L_mciGetYieldProc:
    jmp rax
Thunk_mciGetYieldProc ENDP
Thunk_mciLoadCommandResource PROC
    mov rax, qword ptr [g_pfn_mciLoadCommandResource]
    test rax, rax
    jnz L_mciLoadCommandResource
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciLoadCommandResource]
L_mciLoadCommandResource:
    jmp rax
Thunk_mciLoadCommandResource ENDP
Thunk_mciSendCommandA PROC
    mov rax, qword ptr [g_pfn_mciSendCommandA]
    test rax, rax
    jnz L_mciSendCommandA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSendCommandA]
L_mciSendCommandA:
    jmp rax
Thunk_mciSendCommandA ENDP
Thunk_mciSendCommandW PROC
    mov rax, qword ptr [g_pfn_mciSendCommandW]
    test rax, rax
    jnz L_mciSendCommandW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSendCommandW]
L_mciSendCommandW:
    jmp rax
Thunk_mciSendCommandW ENDP
Thunk_mciSendStringA PROC
    mov rax, qword ptr [g_pfn_mciSendStringA]
    test rax, rax
    jnz L_mciSendStringA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSendStringA]
L_mciSendStringA:
    jmp rax
Thunk_mciSendStringA ENDP
Thunk_mciSendStringW PROC
    mov rax, qword ptr [g_pfn_mciSendStringW]
    test rax, rax
    jnz L_mciSendStringW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSendStringW]
L_mciSendStringW:
    jmp rax
Thunk_mciSendStringW ENDP
Thunk_mciSetDriverData PROC
    mov rax, qword ptr [g_pfn_mciSetDriverData]
    test rax, rax
    jnz L_mciSetDriverData
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSetDriverData]
L_mciSetDriverData:
    jmp rax
Thunk_mciSetDriverData ENDP
Thunk_mciSetYieldProc PROC
    mov rax, qword ptr [g_pfn_mciSetYieldProc]
    test rax, rax
    jnz L_mciSetYieldProc
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mciSetYieldProc]
L_mciSetYieldProc:
    jmp rax
Thunk_mciSetYieldProc ENDP
Thunk_mid32Message PROC
    mov rax, qword ptr [g_pfn_mid32Message]
    test rax, rax
    jnz L_mid32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mid32Message]
L_mid32Message:
    jmp rax
Thunk_mid32Message ENDP
Thunk_midiConnect PROC
    mov rax, qword ptr [g_pfn_midiConnect]
    test rax, rax
    jnz L_midiConnect
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiConnect]
L_midiConnect:
    jmp rax
Thunk_midiConnect ENDP
Thunk_midiDisconnect PROC
    mov rax, qword ptr [g_pfn_midiDisconnect]
    test rax, rax
    jnz L_midiDisconnect
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiDisconnect]
L_midiDisconnect:
    jmp rax
Thunk_midiDisconnect ENDP
Thunk_midiInAddBuffer PROC
    mov rax, qword ptr [g_pfn_midiInAddBuffer]
    test rax, rax
    jnz L_midiInAddBuffer
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInAddBuffer]
L_midiInAddBuffer:
    jmp rax
Thunk_midiInAddBuffer ENDP
Thunk_midiInClose PROC
    mov rax, qword ptr [g_pfn_midiInClose]
    test rax, rax
    jnz L_midiInClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInClose]
L_midiInClose:
    jmp rax
Thunk_midiInClose ENDP
Thunk_midiInGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_midiInGetDevCapsA]
    test rax, rax
    jnz L_midiInGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetDevCapsA]
L_midiInGetDevCapsA:
    jmp rax
Thunk_midiInGetDevCapsA ENDP
Thunk_midiInGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_midiInGetDevCapsW]
    test rax, rax
    jnz L_midiInGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetDevCapsW]
L_midiInGetDevCapsW:
    jmp rax
Thunk_midiInGetDevCapsW ENDP
Thunk_midiInGetErrorTextA PROC
    mov rax, qword ptr [g_pfn_midiInGetErrorTextA]
    test rax, rax
    jnz L_midiInGetErrorTextA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetErrorTextA]
L_midiInGetErrorTextA:
    jmp rax
Thunk_midiInGetErrorTextA ENDP
Thunk_midiInGetErrorTextW PROC
    mov rax, qword ptr [g_pfn_midiInGetErrorTextW]
    test rax, rax
    jnz L_midiInGetErrorTextW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetErrorTextW]
L_midiInGetErrorTextW:
    jmp rax
Thunk_midiInGetErrorTextW ENDP
Thunk_midiInGetID PROC
    mov rax, qword ptr [g_pfn_midiInGetID]
    test rax, rax
    jnz L_midiInGetID
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetID]
L_midiInGetID:
    jmp rax
Thunk_midiInGetID ENDP
Thunk_midiInGetNumDevs PROC
    mov rax, qword ptr [g_pfn_midiInGetNumDevs]
    test rax, rax
    jnz L_midiInGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInGetNumDevs]
L_midiInGetNumDevs:
    jmp rax
Thunk_midiInGetNumDevs ENDP
Thunk_midiInMessage PROC
    mov rax, qword ptr [g_pfn_midiInMessage]
    test rax, rax
    jnz L_midiInMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInMessage]
L_midiInMessage:
    jmp rax
Thunk_midiInMessage ENDP
Thunk_midiInOpen PROC
    mov rax, qword ptr [g_pfn_midiInOpen]
    test rax, rax
    jnz L_midiInOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInOpen]
L_midiInOpen:
    jmp rax
Thunk_midiInOpen ENDP
Thunk_midiInPrepareHeader PROC
    mov rax, qword ptr [g_pfn_midiInPrepareHeader]
    test rax, rax
    jnz L_midiInPrepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInPrepareHeader]
L_midiInPrepareHeader:
    jmp rax
Thunk_midiInPrepareHeader ENDP
Thunk_midiInReset PROC
    mov rax, qword ptr [g_pfn_midiInReset]
    test rax, rax
    jnz L_midiInReset
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInReset]
L_midiInReset:
    jmp rax
Thunk_midiInReset ENDP
Thunk_midiInStart PROC
    mov rax, qword ptr [g_pfn_midiInStart]
    test rax, rax
    jnz L_midiInStart
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInStart]
L_midiInStart:
    jmp rax
Thunk_midiInStart ENDP
Thunk_midiInStop PROC
    mov rax, qword ptr [g_pfn_midiInStop]
    test rax, rax
    jnz L_midiInStop
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInStop]
L_midiInStop:
    jmp rax
Thunk_midiInStop ENDP
Thunk_midiInUnprepareHeader PROC
    mov rax, qword ptr [g_pfn_midiInUnprepareHeader]
    test rax, rax
    jnz L_midiInUnprepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiInUnprepareHeader]
L_midiInUnprepareHeader:
    jmp rax
Thunk_midiInUnprepareHeader ENDP
Thunk_midiOutCacheDrumPatches PROC
    mov rax, qword ptr [g_pfn_midiOutCacheDrumPatches]
    test rax, rax
    jnz L_midiOutCacheDrumPatches
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutCacheDrumPatches]
L_midiOutCacheDrumPatches:
    jmp rax
Thunk_midiOutCacheDrumPatches ENDP
Thunk_midiOutCachePatches PROC
    mov rax, qword ptr [g_pfn_midiOutCachePatches]
    test rax, rax
    jnz L_midiOutCachePatches
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutCachePatches]
L_midiOutCachePatches:
    jmp rax
Thunk_midiOutCachePatches ENDP
Thunk_midiOutClose PROC
    mov rax, qword ptr [g_pfn_midiOutClose]
    test rax, rax
    jnz L_midiOutClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutClose]
L_midiOutClose:
    jmp rax
Thunk_midiOutClose ENDP
Thunk_midiOutGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_midiOutGetDevCapsA]
    test rax, rax
    jnz L_midiOutGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetDevCapsA]
L_midiOutGetDevCapsA:
    jmp rax
Thunk_midiOutGetDevCapsA ENDP
Thunk_midiOutGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_midiOutGetDevCapsW]
    test rax, rax
    jnz L_midiOutGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetDevCapsW]
L_midiOutGetDevCapsW:
    jmp rax
Thunk_midiOutGetDevCapsW ENDP
Thunk_midiOutGetErrorTextA PROC
    mov rax, qword ptr [g_pfn_midiOutGetErrorTextA]
    test rax, rax
    jnz L_midiOutGetErrorTextA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetErrorTextA]
L_midiOutGetErrorTextA:
    jmp rax
Thunk_midiOutGetErrorTextA ENDP
Thunk_midiOutGetErrorTextW PROC
    mov rax, qword ptr [g_pfn_midiOutGetErrorTextW]
    test rax, rax
    jnz L_midiOutGetErrorTextW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetErrorTextW]
L_midiOutGetErrorTextW:
    jmp rax
Thunk_midiOutGetErrorTextW ENDP
Thunk_midiOutGetID PROC
    mov rax, qword ptr [g_pfn_midiOutGetID]
    test rax, rax
    jnz L_midiOutGetID
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetID]
L_midiOutGetID:
    jmp rax
Thunk_midiOutGetID ENDP
Thunk_midiOutGetNumDevs PROC
    mov rax, qword ptr [g_pfn_midiOutGetNumDevs]
    test rax, rax
    jnz L_midiOutGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetNumDevs]
L_midiOutGetNumDevs:
    jmp rax
Thunk_midiOutGetNumDevs ENDP
Thunk_midiOutGetVolume PROC
    mov rax, qword ptr [g_pfn_midiOutGetVolume]
    test rax, rax
    jnz L_midiOutGetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutGetVolume]
L_midiOutGetVolume:
    jmp rax
Thunk_midiOutGetVolume ENDP
Thunk_midiOutLongMsg PROC
    mov rax, qword ptr [g_pfn_midiOutLongMsg]
    test rax, rax
    jnz L_midiOutLongMsg
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutLongMsg]
L_midiOutLongMsg:
    jmp rax
Thunk_midiOutLongMsg ENDP
Thunk_midiOutMessage PROC
    mov rax, qword ptr [g_pfn_midiOutMessage]
    test rax, rax
    jnz L_midiOutMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutMessage]
L_midiOutMessage:
    jmp rax
Thunk_midiOutMessage ENDP
Thunk_midiOutOpen PROC
    mov rax, qword ptr [g_pfn_midiOutOpen]
    test rax, rax
    jnz L_midiOutOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutOpen]
L_midiOutOpen:
    jmp rax
Thunk_midiOutOpen ENDP
Thunk_midiOutPrepareHeader PROC
    mov rax, qword ptr [g_pfn_midiOutPrepareHeader]
    test rax, rax
    jnz L_midiOutPrepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutPrepareHeader]
L_midiOutPrepareHeader:
    jmp rax
Thunk_midiOutPrepareHeader ENDP
Thunk_midiOutReset PROC
    mov rax, qword ptr [g_pfn_midiOutReset]
    test rax, rax
    jnz L_midiOutReset
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutReset]
L_midiOutReset:
    jmp rax
Thunk_midiOutReset ENDP
Thunk_midiOutSetVolume PROC
    mov rax, qword ptr [g_pfn_midiOutSetVolume]
    test rax, rax
    jnz L_midiOutSetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutSetVolume]
L_midiOutSetVolume:
    jmp rax
Thunk_midiOutSetVolume ENDP
Thunk_midiOutShortMsg PROC
    mov rax, qword ptr [g_pfn_midiOutShortMsg]
    test rax, rax
    jnz L_midiOutShortMsg
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutShortMsg]
L_midiOutShortMsg:
    jmp rax
Thunk_midiOutShortMsg ENDP
Thunk_midiOutUnprepareHeader PROC
    mov rax, qword ptr [g_pfn_midiOutUnprepareHeader]
    test rax, rax
    jnz L_midiOutUnprepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiOutUnprepareHeader]
L_midiOutUnprepareHeader:
    jmp rax
Thunk_midiOutUnprepareHeader ENDP
Thunk_midiStreamClose PROC
    mov rax, qword ptr [g_pfn_midiStreamClose]
    test rax, rax
    jnz L_midiStreamClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamClose]
L_midiStreamClose:
    jmp rax
Thunk_midiStreamClose ENDP
Thunk_midiStreamOpen PROC
    mov rax, qword ptr [g_pfn_midiStreamOpen]
    test rax, rax
    jnz L_midiStreamOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamOpen]
L_midiStreamOpen:
    jmp rax
Thunk_midiStreamOpen ENDP
Thunk_midiStreamOut PROC
    mov rax, qword ptr [g_pfn_midiStreamOut]
    test rax, rax
    jnz L_midiStreamOut
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamOut]
L_midiStreamOut:
    jmp rax
Thunk_midiStreamOut ENDP
Thunk_midiStreamPause PROC
    mov rax, qword ptr [g_pfn_midiStreamPause]
    test rax, rax
    jnz L_midiStreamPause
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamPause]
L_midiStreamPause:
    jmp rax
Thunk_midiStreamPause ENDP
Thunk_midiStreamPosition PROC
    mov rax, qword ptr [g_pfn_midiStreamPosition]
    test rax, rax
    jnz L_midiStreamPosition
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamPosition]
L_midiStreamPosition:
    jmp rax
Thunk_midiStreamPosition ENDP
Thunk_midiStreamProperty PROC
    mov rax, qword ptr [g_pfn_midiStreamProperty]
    test rax, rax
    jnz L_midiStreamProperty
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamProperty]
L_midiStreamProperty:
    jmp rax
Thunk_midiStreamProperty ENDP
Thunk_midiStreamRestart PROC
    mov rax, qword ptr [g_pfn_midiStreamRestart]
    test rax, rax
    jnz L_midiStreamRestart
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamRestart]
L_midiStreamRestart:
    jmp rax
Thunk_midiStreamRestart ENDP
Thunk_midiStreamStop PROC
    mov rax, qword ptr [g_pfn_midiStreamStop]
    test rax, rax
    jnz L_midiStreamStop
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_midiStreamStop]
L_midiStreamStop:
    jmp rax
Thunk_midiStreamStop ENDP
Thunk_mixerClose PROC
    mov rax, qword ptr [g_pfn_mixerClose]
    test rax, rax
    jnz L_mixerClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerClose]
L_mixerClose:
    jmp rax
Thunk_mixerClose ENDP
Thunk_mixerGetControlDetailsA PROC
    mov rax, qword ptr [g_pfn_mixerGetControlDetailsA]
    test rax, rax
    jnz L_mixerGetControlDetailsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetControlDetailsA]
L_mixerGetControlDetailsA:
    jmp rax
Thunk_mixerGetControlDetailsA ENDP
Thunk_mixerGetControlDetailsW PROC
    mov rax, qword ptr [g_pfn_mixerGetControlDetailsW]
    test rax, rax
    jnz L_mixerGetControlDetailsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetControlDetailsW]
L_mixerGetControlDetailsW:
    jmp rax
Thunk_mixerGetControlDetailsW ENDP
Thunk_mixerGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_mixerGetDevCapsA]
    test rax, rax
    jnz L_mixerGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetDevCapsA]
L_mixerGetDevCapsA:
    jmp rax
Thunk_mixerGetDevCapsA ENDP
Thunk_mixerGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_mixerGetDevCapsW]
    test rax, rax
    jnz L_mixerGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetDevCapsW]
L_mixerGetDevCapsW:
    jmp rax
Thunk_mixerGetDevCapsW ENDP
Thunk_mixerGetID PROC
    mov rax, qword ptr [g_pfn_mixerGetID]
    test rax, rax
    jnz L_mixerGetID
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetID]
L_mixerGetID:
    jmp rax
Thunk_mixerGetID ENDP
Thunk_mixerGetLineControlsA PROC
    mov rax, qword ptr [g_pfn_mixerGetLineControlsA]
    test rax, rax
    jnz L_mixerGetLineControlsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetLineControlsA]
L_mixerGetLineControlsA:
    jmp rax
Thunk_mixerGetLineControlsA ENDP
Thunk_mixerGetLineControlsW PROC
    mov rax, qword ptr [g_pfn_mixerGetLineControlsW]
    test rax, rax
    jnz L_mixerGetLineControlsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetLineControlsW]
L_mixerGetLineControlsW:
    jmp rax
Thunk_mixerGetLineControlsW ENDP
Thunk_mixerGetLineInfoA PROC
    mov rax, qword ptr [g_pfn_mixerGetLineInfoA]
    test rax, rax
    jnz L_mixerGetLineInfoA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetLineInfoA]
L_mixerGetLineInfoA:
    jmp rax
Thunk_mixerGetLineInfoA ENDP
Thunk_mixerGetLineInfoW PROC
    mov rax, qword ptr [g_pfn_mixerGetLineInfoW]
    test rax, rax
    jnz L_mixerGetLineInfoW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetLineInfoW]
L_mixerGetLineInfoW:
    jmp rax
Thunk_mixerGetLineInfoW ENDP
Thunk_mixerGetNumDevs PROC
    mov rax, qword ptr [g_pfn_mixerGetNumDevs]
    test rax, rax
    jnz L_mixerGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerGetNumDevs]
L_mixerGetNumDevs:
    jmp rax
Thunk_mixerGetNumDevs ENDP
Thunk_mixerMessage PROC
    mov rax, qword ptr [g_pfn_mixerMessage]
    test rax, rax
    jnz L_mixerMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerMessage]
L_mixerMessage:
    jmp rax
Thunk_mixerMessage ENDP
Thunk_mixerOpen PROC
    mov rax, qword ptr [g_pfn_mixerOpen]
    test rax, rax
    jnz L_mixerOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerOpen]
L_mixerOpen:
    jmp rax
Thunk_mixerOpen ENDP
Thunk_mixerSetControlDetails PROC
    mov rax, qword ptr [g_pfn_mixerSetControlDetails]
    test rax, rax
    jnz L_mixerSetControlDetails
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mixerSetControlDetails]
L_mixerSetControlDetails:
    jmp rax
Thunk_mixerSetControlDetails ENDP
Thunk_mmDrvInstall PROC
    mov rax, qword ptr [g_pfn_mmDrvInstall]
    test rax, rax
    jnz L_mmDrvInstall
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmDrvInstall]
L_mmDrvInstall:
    jmp rax
Thunk_mmDrvInstall ENDP
Thunk_mmGetCurrentTask PROC
    mov rax, qword ptr [g_pfn_mmGetCurrentTask]
    test rax, rax
    jnz L_mmGetCurrentTask
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmGetCurrentTask]
L_mmGetCurrentTask:
    jmp rax
Thunk_mmGetCurrentTask ENDP
Thunk_mmTaskBlock PROC
    mov rax, qword ptr [g_pfn_mmTaskBlock]
    test rax, rax
    jnz L_mmTaskBlock
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmTaskBlock]
L_mmTaskBlock:
    jmp rax
Thunk_mmTaskBlock ENDP
Thunk_mmTaskCreate PROC
    mov rax, qword ptr [g_pfn_mmTaskCreate]
    test rax, rax
    jnz L_mmTaskCreate
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmTaskCreate]
L_mmTaskCreate:
    jmp rax
Thunk_mmTaskCreate ENDP
Thunk_mmTaskSignal PROC
    mov rax, qword ptr [g_pfn_mmTaskSignal]
    test rax, rax
    jnz L_mmTaskSignal
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmTaskSignal]
L_mmTaskSignal:
    jmp rax
Thunk_mmTaskSignal ENDP
Thunk_mmTaskYield PROC
    mov rax, qword ptr [g_pfn_mmTaskYield]
    test rax, rax
    jnz L_mmTaskYield
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmTaskYield]
L_mmTaskYield:
    jmp rax
Thunk_mmTaskYield ENDP
Thunk_mmioAdvance PROC
    mov rax, qword ptr [g_pfn_mmioAdvance]
    test rax, rax
    jnz L_mmioAdvance
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioAdvance]
L_mmioAdvance:
    jmp rax
Thunk_mmioAdvance ENDP
Thunk_mmioAscend PROC
    mov rax, qword ptr [g_pfn_mmioAscend]
    test rax, rax
    jnz L_mmioAscend
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioAscend]
L_mmioAscend:
    jmp rax
Thunk_mmioAscend ENDP
Thunk_mmioClose PROC
    mov rax, qword ptr [g_pfn_mmioClose]
    test rax, rax
    jnz L_mmioClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioClose]
L_mmioClose:
    jmp rax
Thunk_mmioClose ENDP
Thunk_mmioCreateChunk PROC
    mov rax, qword ptr [g_pfn_mmioCreateChunk]
    test rax, rax
    jnz L_mmioCreateChunk
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioCreateChunk]
L_mmioCreateChunk:
    jmp rax
Thunk_mmioCreateChunk ENDP
Thunk_mmioDescend PROC
    mov rax, qword ptr [g_pfn_mmioDescend]
    test rax, rax
    jnz L_mmioDescend
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioDescend]
L_mmioDescend:
    jmp rax
Thunk_mmioDescend ENDP
Thunk_mmioFlush PROC
    mov rax, qword ptr [g_pfn_mmioFlush]
    test rax, rax
    jnz L_mmioFlush
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioFlush]
L_mmioFlush:
    jmp rax
Thunk_mmioFlush ENDP
Thunk_mmioGetInfo PROC
    mov rax, qword ptr [g_pfn_mmioGetInfo]
    test rax, rax
    jnz L_mmioGetInfo
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioGetInfo]
L_mmioGetInfo:
    jmp rax
Thunk_mmioGetInfo ENDP
Thunk_mmioInstallIOProcA PROC
    mov rax, qword ptr [g_pfn_mmioInstallIOProcA]
    test rax, rax
    jnz L_mmioInstallIOProcA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioInstallIOProcA]
L_mmioInstallIOProcA:
    jmp rax
Thunk_mmioInstallIOProcA ENDP
Thunk_mmioInstallIOProcW PROC
    mov rax, qword ptr [g_pfn_mmioInstallIOProcW]
    test rax, rax
    jnz L_mmioInstallIOProcW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioInstallIOProcW]
L_mmioInstallIOProcW:
    jmp rax
Thunk_mmioInstallIOProcW ENDP
Thunk_mmioOpenA PROC
    mov rax, qword ptr [g_pfn_mmioOpenA]
    test rax, rax
    jnz L_mmioOpenA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioOpenA]
L_mmioOpenA:
    jmp rax
Thunk_mmioOpenA ENDP
Thunk_mmioOpenW PROC
    mov rax, qword ptr [g_pfn_mmioOpenW]
    test rax, rax
    jnz L_mmioOpenW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioOpenW]
L_mmioOpenW:
    jmp rax
Thunk_mmioOpenW ENDP
Thunk_mmioRead PROC
    mov rax, qword ptr [g_pfn_mmioRead]
    test rax, rax
    jnz L_mmioRead
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioRead]
L_mmioRead:
    jmp rax
Thunk_mmioRead ENDP
Thunk_mmioRenameA PROC
    mov rax, qword ptr [g_pfn_mmioRenameA]
    test rax, rax
    jnz L_mmioRenameA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioRenameA]
L_mmioRenameA:
    jmp rax
Thunk_mmioRenameA ENDP
Thunk_mmioRenameW PROC
    mov rax, qword ptr [g_pfn_mmioRenameW]
    test rax, rax
    jnz L_mmioRenameW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioRenameW]
L_mmioRenameW:
    jmp rax
Thunk_mmioRenameW ENDP
Thunk_mmioSeek PROC
    mov rax, qword ptr [g_pfn_mmioSeek]
    test rax, rax
    jnz L_mmioSeek
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioSeek]
L_mmioSeek:
    jmp rax
Thunk_mmioSeek ENDP
Thunk_mmioSendMessage PROC
    mov rax, qword ptr [g_pfn_mmioSendMessage]
    test rax, rax
    jnz L_mmioSendMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioSendMessage]
L_mmioSendMessage:
    jmp rax
Thunk_mmioSendMessage ENDP
Thunk_mmioSetBuffer PROC
    mov rax, qword ptr [g_pfn_mmioSetBuffer]
    test rax, rax
    jnz L_mmioSetBuffer
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioSetBuffer]
L_mmioSetBuffer:
    jmp rax
Thunk_mmioSetBuffer ENDP
Thunk_mmioSetInfo PROC
    mov rax, qword ptr [g_pfn_mmioSetInfo]
    test rax, rax
    jnz L_mmioSetInfo
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioSetInfo]
L_mmioSetInfo:
    jmp rax
Thunk_mmioSetInfo ENDP
Thunk_mmioStringToFOURCCA PROC
    mov rax, qword ptr [g_pfn_mmioStringToFOURCCA]
    test rax, rax
    jnz L_mmioStringToFOURCCA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioStringToFOURCCA]
L_mmioStringToFOURCCA:
    jmp rax
Thunk_mmioStringToFOURCCA ENDP
Thunk_mmioStringToFOURCCW PROC
    mov rax, qword ptr [g_pfn_mmioStringToFOURCCW]
    test rax, rax
    jnz L_mmioStringToFOURCCW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioStringToFOURCCW]
L_mmioStringToFOURCCW:
    jmp rax
Thunk_mmioStringToFOURCCW ENDP
Thunk_mmioWrite PROC
    mov rax, qword ptr [g_pfn_mmioWrite]
    test rax, rax
    jnz L_mmioWrite
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmioWrite]
L_mmioWrite:
    jmp rax
Thunk_mmioWrite ENDP
Thunk_mmsystemGetVersion PROC
    mov rax, qword ptr [g_pfn_mmsystemGetVersion]
    test rax, rax
    jnz L_mmsystemGetVersion
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mmsystemGetVersion]
L_mmsystemGetVersion:
    jmp rax
Thunk_mmsystemGetVersion ENDP
Thunk_mod32Message PROC
    mov rax, qword ptr [g_pfn_mod32Message]
    test rax, rax
    jnz L_mod32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mod32Message]
L_mod32Message:
    jmp rax
Thunk_mod32Message ENDP
Thunk_mxd32Message PROC
    mov rax, qword ptr [g_pfn_mxd32Message]
    test rax, rax
    jnz L_mxd32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_mxd32Message]
L_mxd32Message:
    jmp rax
Thunk_mxd32Message ENDP
Thunk_sndPlaySoundA PROC
    mov rax, qword ptr [g_pfn_sndPlaySoundA]
    test rax, rax
    jnz L_sndPlaySoundA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_sndPlaySoundA]
L_sndPlaySoundA:
    jmp rax
Thunk_sndPlaySoundA ENDP
Thunk_sndPlaySoundW PROC
    mov rax, qword ptr [g_pfn_sndPlaySoundW]
    test rax, rax
    jnz L_sndPlaySoundW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_sndPlaySoundW]
L_sndPlaySoundW:
    jmp rax
Thunk_sndPlaySoundW ENDP
Thunk_tid32Message PROC
    mov rax, qword ptr [g_pfn_tid32Message]
    test rax, rax
    jnz L_tid32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_tid32Message]
L_tid32Message:
    jmp rax
Thunk_tid32Message ENDP
Thunk_timeBeginPeriod PROC
    mov rax, qword ptr [g_pfn_timeBeginPeriod]
    test rax, rax
    jnz L_timeBeginPeriod
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeBeginPeriod]
L_timeBeginPeriod:
    jmp rax
Thunk_timeBeginPeriod ENDP
Thunk_timeEndPeriod PROC
    mov rax, qword ptr [g_pfn_timeEndPeriod]
    test rax, rax
    jnz L_timeEndPeriod
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeEndPeriod]
L_timeEndPeriod:
    jmp rax
Thunk_timeEndPeriod ENDP
Thunk_timeGetDevCaps PROC
    mov rax, qword ptr [g_pfn_timeGetDevCaps]
    test rax, rax
    jnz L_timeGetDevCaps
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeGetDevCaps]
L_timeGetDevCaps:
    jmp rax
Thunk_timeGetDevCaps ENDP
Thunk_timeGetSystemTime PROC
    mov rax, qword ptr [g_pfn_timeGetSystemTime]
    test rax, rax
    jnz L_timeGetSystemTime
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeGetSystemTime]
L_timeGetSystemTime:
    jmp rax
Thunk_timeGetSystemTime ENDP
Thunk_timeGetTime PROC
    mov rax, qword ptr [g_pfn_timeGetTime]
    test rax, rax
    jnz L_timeGetTime
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeGetTime]
L_timeGetTime:
    jmp rax
Thunk_timeGetTime ENDP
Thunk_timeKillEvent PROC
    mov rax, qword ptr [g_pfn_timeKillEvent]
    test rax, rax
    jnz L_timeKillEvent
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeKillEvent]
L_timeKillEvent:
    jmp rax
Thunk_timeKillEvent ENDP
Thunk_timeSetEvent PROC
    mov rax, qword ptr [g_pfn_timeSetEvent]
    test rax, rax
    jnz L_timeSetEvent
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_timeSetEvent]
L_timeSetEvent:
    jmp rax
Thunk_timeSetEvent ENDP
Thunk_waveInAddBuffer PROC
    mov rax, qword ptr [g_pfn_waveInAddBuffer]
    test rax, rax
    jnz L_waveInAddBuffer
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInAddBuffer]
L_waveInAddBuffer:
    jmp rax
Thunk_waveInAddBuffer ENDP
Thunk_waveInClose PROC
    mov rax, qword ptr [g_pfn_waveInClose]
    test rax, rax
    jnz L_waveInClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInClose]
L_waveInClose:
    jmp rax
Thunk_waveInClose ENDP
Thunk_waveInGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_waveInGetDevCapsA]
    test rax, rax
    jnz L_waveInGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetDevCapsA]
L_waveInGetDevCapsA:
    jmp rax
Thunk_waveInGetDevCapsA ENDP
Thunk_waveInGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_waveInGetDevCapsW]
    test rax, rax
    jnz L_waveInGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetDevCapsW]
L_waveInGetDevCapsW:
    jmp rax
Thunk_waveInGetDevCapsW ENDP
Thunk_waveInGetErrorTextA PROC
    mov rax, qword ptr [g_pfn_waveInGetErrorTextA]
    test rax, rax
    jnz L_waveInGetErrorTextA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetErrorTextA]
L_waveInGetErrorTextA:
    jmp rax
Thunk_waveInGetErrorTextA ENDP
Thunk_waveInGetErrorTextW PROC
    mov rax, qword ptr [g_pfn_waveInGetErrorTextW]
    test rax, rax
    jnz L_waveInGetErrorTextW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetErrorTextW]
L_waveInGetErrorTextW:
    jmp rax
Thunk_waveInGetErrorTextW ENDP
Thunk_waveInGetID PROC
    mov rax, qword ptr [g_pfn_waveInGetID]
    test rax, rax
    jnz L_waveInGetID
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetID]
L_waveInGetID:
    jmp rax
Thunk_waveInGetID ENDP
Thunk_waveInGetNumDevs PROC
    mov rax, qword ptr [g_pfn_waveInGetNumDevs]
    test rax, rax
    jnz L_waveInGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetNumDevs]
L_waveInGetNumDevs:
    jmp rax
Thunk_waveInGetNumDevs ENDP
Thunk_waveInGetPosition PROC
    mov rax, qword ptr [g_pfn_waveInGetPosition]
    test rax, rax
    jnz L_waveInGetPosition
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInGetPosition]
L_waveInGetPosition:
    jmp rax
Thunk_waveInGetPosition ENDP
Thunk_waveInMessage PROC
    mov rax, qword ptr [g_pfn_waveInMessage]
    test rax, rax
    jnz L_waveInMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInMessage]
L_waveInMessage:
    jmp rax
Thunk_waveInMessage ENDP
Thunk_waveInOpen PROC
    mov rax, qword ptr [g_pfn_waveInOpen]
    test rax, rax
    jnz L_waveInOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInOpen]
L_waveInOpen:
    jmp rax
Thunk_waveInOpen ENDP
Thunk_waveInPrepareHeader PROC
    mov rax, qword ptr [g_pfn_waveInPrepareHeader]
    test rax, rax
    jnz L_waveInPrepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInPrepareHeader]
L_waveInPrepareHeader:
    jmp rax
Thunk_waveInPrepareHeader ENDP
Thunk_waveInReset PROC
    mov rax, qword ptr [g_pfn_waveInReset]
    test rax, rax
    jnz L_waveInReset
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInReset]
L_waveInReset:
    jmp rax
Thunk_waveInReset ENDP
Thunk_waveInStart PROC
    mov rax, qword ptr [g_pfn_waveInStart]
    test rax, rax
    jnz L_waveInStart
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInStart]
L_waveInStart:
    jmp rax
Thunk_waveInStart ENDP
Thunk_waveInStop PROC
    mov rax, qword ptr [g_pfn_waveInStop]
    test rax, rax
    jnz L_waveInStop
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInStop]
L_waveInStop:
    jmp rax
Thunk_waveInStop ENDP
Thunk_waveInUnprepareHeader PROC
    mov rax, qword ptr [g_pfn_waveInUnprepareHeader]
    test rax, rax
    jnz L_waveInUnprepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveInUnprepareHeader]
L_waveInUnprepareHeader:
    jmp rax
Thunk_waveInUnprepareHeader ENDP
Thunk_waveOutBreakLoop PROC
    mov rax, qword ptr [g_pfn_waveOutBreakLoop]
    test rax, rax
    jnz L_waveOutBreakLoop
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutBreakLoop]
L_waveOutBreakLoop:
    jmp rax
Thunk_waveOutBreakLoop ENDP
Thunk_waveOutClose PROC
    mov rax, qword ptr [g_pfn_waveOutClose]
    test rax, rax
    jnz L_waveOutClose
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutClose]
L_waveOutClose:
    jmp rax
Thunk_waveOutClose ENDP
Thunk_waveOutGetDevCapsA PROC
    mov rax, qword ptr [g_pfn_waveOutGetDevCapsA]
    test rax, rax
    jnz L_waveOutGetDevCapsA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetDevCapsA]
L_waveOutGetDevCapsA:
    jmp rax
Thunk_waveOutGetDevCapsA ENDP
Thunk_waveOutGetDevCapsW PROC
    mov rax, qword ptr [g_pfn_waveOutGetDevCapsW]
    test rax, rax
    jnz L_waveOutGetDevCapsW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetDevCapsW]
L_waveOutGetDevCapsW:
    jmp rax
Thunk_waveOutGetDevCapsW ENDP
Thunk_waveOutGetErrorTextA PROC
    mov rax, qword ptr [g_pfn_waveOutGetErrorTextA]
    test rax, rax
    jnz L_waveOutGetErrorTextA
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetErrorTextA]
L_waveOutGetErrorTextA:
    jmp rax
Thunk_waveOutGetErrorTextA ENDP
Thunk_waveOutGetErrorTextW PROC
    mov rax, qword ptr [g_pfn_waveOutGetErrorTextW]
    test rax, rax
    jnz L_waveOutGetErrorTextW
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetErrorTextW]
L_waveOutGetErrorTextW:
    jmp rax
Thunk_waveOutGetErrorTextW ENDP
Thunk_waveOutGetID PROC
    mov rax, qword ptr [g_pfn_waveOutGetID]
    test rax, rax
    jnz L_waveOutGetID
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetID]
L_waveOutGetID:
    jmp rax
Thunk_waveOutGetID ENDP
Thunk_waveOutGetNumDevs PROC
    mov rax, qword ptr [g_pfn_waveOutGetNumDevs]
    test rax, rax
    jnz L_waveOutGetNumDevs
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetNumDevs]
L_waveOutGetNumDevs:
    jmp rax
Thunk_waveOutGetNumDevs ENDP
Thunk_waveOutGetPitch PROC
    mov rax, qword ptr [g_pfn_waveOutGetPitch]
    test rax, rax
    jnz L_waveOutGetPitch
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetPitch]
L_waveOutGetPitch:
    jmp rax
Thunk_waveOutGetPitch ENDP
Thunk_waveOutGetPlaybackRate PROC
    mov rax, qword ptr [g_pfn_waveOutGetPlaybackRate]
    test rax, rax
    jnz L_waveOutGetPlaybackRate
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetPlaybackRate]
L_waveOutGetPlaybackRate:
    jmp rax
Thunk_waveOutGetPlaybackRate ENDP
Thunk_waveOutGetPosition PROC
    mov rax, qword ptr [g_pfn_waveOutGetPosition]
    test rax, rax
    jnz L_waveOutGetPosition
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetPosition]
L_waveOutGetPosition:
    jmp rax
Thunk_waveOutGetPosition ENDP
Thunk_waveOutGetVolume PROC
    mov rax, qword ptr [g_pfn_waveOutGetVolume]
    test rax, rax
    jnz L_waveOutGetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutGetVolume]
L_waveOutGetVolume:
    jmp rax
Thunk_waveOutGetVolume ENDP
Thunk_waveOutMessage PROC
    mov rax, qword ptr [g_pfn_waveOutMessage]
    test rax, rax
    jnz L_waveOutMessage
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutMessage]
L_waveOutMessage:
    jmp rax
Thunk_waveOutMessage ENDP
Thunk_waveOutOpen PROC
    mov rax, qword ptr [g_pfn_waveOutOpen]
    test rax, rax
    jnz L_waveOutOpen
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutOpen]
L_waveOutOpen:
    jmp rax
Thunk_waveOutOpen ENDP
Thunk_waveOutPause PROC
    mov rax, qword ptr [g_pfn_waveOutPause]
    test rax, rax
    jnz L_waveOutPause
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutPause]
L_waveOutPause:
    jmp rax
Thunk_waveOutPause ENDP
Thunk_waveOutPrepareHeader PROC
    mov rax, qword ptr [g_pfn_waveOutPrepareHeader]
    test rax, rax
    jnz L_waveOutPrepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutPrepareHeader]
L_waveOutPrepareHeader:
    jmp rax
Thunk_waveOutPrepareHeader ENDP
Thunk_waveOutReset PROC
    mov rax, qword ptr [g_pfn_waveOutReset]
    test rax, rax
    jnz L_waveOutReset
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutReset]
L_waveOutReset:
    jmp rax
Thunk_waveOutReset ENDP
Thunk_waveOutRestart PROC
    mov rax, qword ptr [g_pfn_waveOutRestart]
    test rax, rax
    jnz L_waveOutRestart
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutRestart]
L_waveOutRestart:
    jmp rax
Thunk_waveOutRestart ENDP
Thunk_waveOutSetPitch PROC
    mov rax, qword ptr [g_pfn_waveOutSetPitch]
    test rax, rax
    jnz L_waveOutSetPitch
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutSetPitch]
L_waveOutSetPitch:
    jmp rax
Thunk_waveOutSetPitch ENDP
Thunk_waveOutSetPlaybackRate PROC
    mov rax, qword ptr [g_pfn_waveOutSetPlaybackRate]
    test rax, rax
    jnz L_waveOutSetPlaybackRate
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutSetPlaybackRate]
L_waveOutSetPlaybackRate:
    jmp rax
Thunk_waveOutSetPlaybackRate ENDP
Thunk_waveOutSetVolume PROC
    mov rax, qword ptr [g_pfn_waveOutSetVolume]
    test rax, rax
    jnz L_waveOutSetVolume
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutSetVolume]
L_waveOutSetVolume:
    jmp rax
Thunk_waveOutSetVolume ENDP
Thunk_waveOutUnprepareHeader PROC
    mov rax, qword ptr [g_pfn_waveOutUnprepareHeader]
    test rax, rax
    jnz L_waveOutUnprepareHeader
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutUnprepareHeader]
L_waveOutUnprepareHeader:
    jmp rax
Thunk_waveOutUnprepareHeader ENDP
Thunk_waveOutWrite PROC
    mov rax, qword ptr [g_pfn_waveOutWrite]
    test rax, rax
    jnz L_waveOutWrite
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_waveOutWrite]
L_waveOutWrite:
    jmp rax
Thunk_waveOutWrite ENDP
Thunk_wid32Message PROC
    mov rax, qword ptr [g_pfn_wid32Message]
    test rax, rax
    jnz L_wid32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_wid32Message]
L_wid32Message:
    jmp rax
Thunk_wid32Message ENDP
Thunk_wod32Message PROC
    mov rax, qword ptr [g_pfn_wod32Message]
    test rax, rax
    jnz L_wod32Message
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 68h
    movdqu xmmword ptr [rsp+20h], xmm0
    movdqu xmmword ptr [rsp+30h], xmm1
    movdqu xmmword ptr [rsp+40h], xmm2
    movdqu xmmword ptr [rsp+50h], xmm3
    call OnrResolveProxyEarly
    movdqu xmm0, xmmword ptr [rsp+20h]
    movdqu xmm1, xmmword ptr [rsp+30h]
    movdqu xmm2, xmmword ptr [rsp+40h]
    movdqu xmm3, xmmword ptr [rsp+50h]
    add rsp, 68h
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov rax, qword ptr [g_pfn_wod32Message]
L_wod32Message:
    jmp rax
Thunk_wod32Message ENDP
END
