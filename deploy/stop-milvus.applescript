-- 在项目根目录重新构建
-- /usr/bin/osacompile -o "停止 Milvus.app" deploy/stop-milvus.applescript
-- /usr/bin/plutil -replace CFBundleIdentifier -string local.mercuryagent.stop-milvus "停止 Milvus.app/Contents/Info.plist"
-- /usr/bin/codesign --force --sign - --identifier local.mercuryagent.stop-milvus "停止 Milvus.app"

on run
    activate
    set appPath to POSIX path of (path to me)
    set projectDir to do shell script "/usr/bin/dirname " & quoted form of appPath
    set helperPath to projectDir & "/deploy/stop-milvus.sh"
    try
        do shell script "/bin/test -f " & quoted form of helperPath
    on error
        display alert "找不到停止脚本" message "请把「停止 Milvus」放在 mercuryAgent 项目目录中，与 deploy 文件夹并列。" as warning
        return
    end try

    display dialog "停止后，长期记忆会暂停读写，DBX 会断开与 Milvus 的连接。已保存的数据会保留。" with title "停止本机 Milvus？" buttons {"取消", "停止 Milvus"} default button "取消" cancel button "取消"

    set progress description to "正在停止 Milvus…"
    try
        set output to do shell script "/bin/bash " & quoted form of helperPath
        set statusLine to last paragraph of output
        if statusLine is "stopped" then
            set notice to "Milvus 和专用虚拟机均已停止。"
        else if statusLine is "container_stopped" then
            set notice to "Milvus 已停止。其他容器仍在使用虚拟机，虚拟机会继续运行。"
        else
            error "Unexpected status"
        end if
    on error
        set progress description to ""
        display alert "未能确认 Milvus 已停止" message "请检查本机 Colima 和 Docker 是否可用，然后重试。" as warning
        return
    end try
    set progress description to ""
    display dialog notice & return & "下次启动 mercuryAgent 时，Milvus 会自动启动。" with title "停止 Milvus" buttons {"好"} default button "好"
end run
