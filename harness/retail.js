// 客户凭据仅驻留本页，地址和付款信息通过本地表单提交。
const retail = {
  active:false, token:'', person:null, offset:0,
  async api(path,body){
    const res=await fetch('/api/retail/'+path,{method:body?'POST':'GET',
      headers:{'X-Customer-Token':this.token,'Content-Type':'application/json'},
      body:body?JSON.stringify(body):undefined})
    const data=await res.json()
    if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'请核对填写内容')
    return data
  },
  start(online){
    this.online=online
    this.active=true
    $('#retail').hidden=false
    $('#retailAdmin').hidden=false
    $('#access').onsubmit=e=>{
      e.preventDefault()
      this.login(Object.fromEntries(new FormData(e.target)))
    }
    if(localTest){
      $('#accessHint').textContent='填写模拟邮箱，或填写姓名与邮编。'
      $('#enter').onclick=()=>this.login({email:$('#sample').value})
      $('#manual').onclick=()=>{
        $('#access').hidden=!$('#access').hidden
        if(!$('#access').hidden)$('#access [name=email]').focus()
      }
    }
    $('#directory').onclick=()=>this.directory()
    this.logout()
  },
  async samples(){
    const pick=$('#sample')
    $('#enter').disabled=true
    pick.replaceChildren()
    el(pick,'option','正在加载模拟客户…').value=''
    try{
      const rows=await admin('retail/customers?samples=true')
      if(!rows.length)throw Error('暂无可用的测试客户')
      pick.replaceChildren()
      for(const c of rows)el(pick,'option',c.name+' · '+c.statuses).value=c.email
      $('#enter').disabled=false
    }catch(e){
      if(!this.token){
        $('#quick').hidden=true;$('#access').hidden=false
        $('#identityError').textContent=e.message
      }
    }
  },
  async login(values){
    if(busy)return
    busy=true
    $('#identityError').textContent=''
    try{
      const result=await this.api('auth',values)
      this.token=result.token
      sid=result.session_id
      await this.refresh()
      $('#access').reset()
      $('#access').hidden=true;$('#quick').hidden=true
      this.welcome()
    }catch(e){
      if(this.token)this.logout()
      $('#identityError').textContent=e.message
    }finally{busy=false}
  },
  logout(){
    if(this.token)this.api('logout',{}).catch(()=>{})
    this.token='';this.person=null;identity=localTest?'选择模拟客户':'待核验模拟客户'
    $('#access').hidden=localTest;$('#quick').hidden=!localTest
    $('#identityError').textContent=''
    $('#account').hidden=true;$('#account').open=false
    $('#orderDesk').replaceChildren()
    $('#proposal').replaceChildren()
    $('#examples').replaceChildren()
    $('#status').textContent=identity
    box.disabled=true;box.value=''
    feed.replaceChildren();trace.replaceChildren()
    el(trace,'h3','τ²-Bench · 中文零售')
    if(localTest){
      this.samples()
      el(trace,'p','点击「巡检与审批」可直接查看告警和工单，在「τ² 测试身份与模拟交易」中可选择更多客户。','muted')
      say('选择一位模拟客户，点「开始测试」即可查单或咨询。切换客户请点「新会话」。')
      return
    }
    el(trace,'p','用终端显示的模拟邮箱登录。后台人员可在巡检与审批中查找其他测试身份。','muted')
    say('请先核验模拟客户身份。仅使用数据集资料，请勿填写真实个人信息。')
  },
  welcome(){
    box.disabled=false
    feed.replaceChildren();trace.replaceChildren()
    el(trace,'h3','查询与办理')
    el(trace,'p','可用单号查询，也可以打开订单与办理查看明细、替换规格和支付方式。业务提交前会展示确认单。','muted')
    say('身份已核验。您有 '+this.person.orders.length+' 笔订单。要查询哪一笔？')
    $('#examples').replaceChildren()
    const options=['我的订单有哪些？']
    if(this.online)options.push('退货和换货分别有什么条件？','怎么更换支付方式？')
    if(this.person.orders.length)options.unshift('查询订单 '+this.person.orders[0].单号)
    for(const q of options)el($('#examples'),'button',q).onclick=()=>{if(!busy){box.value=q;$('#ask').requestSubmit()}}
  },
  async refresh(){
    const id=this.token
    const [person,accountActions]=await Promise.all([this.api('me'),this.api('actions')])
    if(id!==this.token)return
    this.person=person
    identity=person.name.last_name+person.name.first_name+' · τ² 中文零售'
    $('#status').textContent=identity
    $('#account').hidden=false
    const root=$('#orderDesk')
    root.replaceChildren()
    const profile=el(root,'details')
    el(profile,'summary','查看模拟账户和默认地址')
    el(profile,'small',person.email+' · '+Object.values(person.address).join(' '))
    el(root,'small',Object.entries(person.methods).map(([k,m])=>k+' '+m.类型+(m.余额元!=null?' ¥'+m.余额元:'')).join(' / '))
    const row=el(root,'div','','row')
    const orders=el(row,'select');orders.id='orderPick';orders.setAttribute('aria-label','我的订单')
    for(const o of person.orders)el(orders,'option',o.单号+' · '+o.状态+' · '+o.商品).value=o.单号
    for(const spec of accountActions)el(row,'button',spec.label).onclick=()=>this.form(root,null,spec)
    const info=el(root,'div');info.id='orderInfo'
    const action=el(root,'div');action.id='operation'
    const show=async()=>{
      const selected=orders.value
      action.replaceChildren();info.replaceChildren()
      if(!selected){info.textContent='暂无订单';return}
      try{
        const [order,operations]=await Promise.all([
          this.api('orders/'+selected),this.api('actions?order_id='+encodeURIComponent(selected))])
        if(selected!==orders.value||id!==this.token)return
        info.replaceChildren()
        el(info,'strong',order.原单号+' · '+order.状态+' · 净支付 ¥'+order.实付元+' · '+order.支付方式)
        const shipping=el(info,'details')
        el(shipping,'summary','查看收货地址')
        el(shipping,'small',Object.values(order.收货地址).join(' '))
        if(order.运单号.length)el(info,'small','运单 · '+order.运单号.join('、'))
        for(const line of order.明细)el(info,'p',line.行号+'. '+line.商品+' '+line.规格号+' · '+Object.values(line.选项).join(' / ')+' · ¥'+line.单价元)
        for(const spec of operations)el(info,'button',spec.label).onclick=()=>this.form(root,order,spec)
        const receipts=el(info,'details');el(receipts,'summary','支付记录')
        for(const e of order.交易记录)el(receipts,'p',e.方式+' · '+(e.类别==='payment'?'支付':'退回')+' ¥'+e.金额元)
      }catch(e){if(selected===orders.value&&id===this.token)info.textContent=e.message}
    }
    orders.onchange=show
    const catalog=el(root,'details')
    el(catalog,'summary','商品与可用规格')
    catalog.ontoggle=async()=>{
      if(!catalog.open||catalog.querySelector('select'))return
      try{
        const names=await this.api('products')
        const pick=el(catalog,'select');pick.setAttribute('aria-label','商品')
        for(const name of names)el(pick,'option',name)
        const results=el(catalog,'div')
        pick.onchange=async()=>{
          const key=pick.value
          try{
            const rows=await this.api('products?q='+encodeURIComponent(key))
            if(pick.value!==key)return
            results.replaceChildren()
            for(const r of rows)el(results,'p',this.variant(r)+(r.可选?'':' · 暂不可选'))
          }catch(e){results.textContent=e.message}
        }
        pick.onchange()
      }catch(e){el(catalog,'p',e.message,'risk')}
    }
    await show()
  },
  variant(r){return r.规格号+' · '+Object.values(r.选项).join(' / ')+' · ¥'+r.单价元},
  async form(root,order,spec){
    const host=root.querySelector('#operation'),token=this.token
    host.replaceChildren()
    const form=el(host,'div','','report'),readers=[]
    const select=(title,values)=>{
      const label=el(form,'label',title),pick=el(label,'select')
      el(pick,'option','请选择').value=''
      for(const [key,value] of Object.entries(values))el(pick,'option',value).value=key
      return pick
    }
    const message=el(form,'p','','risk')
    try{
      if(spec.fields.some(f=>f.paired&&!f.options)){
        const path='actions?order_id='+encodeURIComponent(order.单号)+'&action='+encodeURIComponent(spec.action)
        const [current]=await this.api(path)
        if(token!==this.token||!host.contains(form))return
        if(!current||current.action!==spec.action)throw Error('当前订单已不适用此操作，请刷新订单')
        spec=current
      }
      for(const field of spec.fields){
        const {name,kind,label,paired}=field
        if(kind==='select'){
          const pick=select(label,field.options)
          readers.push(request=>{
            if(!pick.value)throw Error('请选择'+label)
            request[name]=pick.value
          })
        }else if(kind==='address'){
          const inputs=field.inputs.map(input=>{
            const node=el(form,'input')
            node.placeholder=input.label+(input.required?'':'（可选）')
            node.setAttribute('aria-label',node.placeholder)
            node.maxLength=input.maxLength
            node.value=(order?.收货地址||this.person.address)[input.name]||''
            return {input,node}
          })
          readers.push(request=>{
            request[name]={}
            for(const {input,node} of inputs){
              const value=node.value.trim()
              if(!value&&input.required)throw Error('请填写'+input.label)
              request[name][input.name]=value
            }
          })
        }else if(kind==='lines'){
          const rows=[]
          el(form,'p','一次选齐要办理的商品。未选择的行保持原状。')
          for(const line of order.明细){
            const title='第 '+line.行号+' 项 '+line.商品+' · '+line.规格号
            if(paired){
              const options=field.options[line.行号]
              rows.push([line.行号,select(title,Object.fromEntries(options.map(x=>[x.规格号,this.variant(x)])))])
            }else{
              const box=el(el(form,'label',title),'input')
              box.type='checkbox'
              rows.push([line.行号,box])
            }
          }
          readers.push(request=>{
            const selected=rows.filter(([,pick])=>paired?pick.value:pick.checked)
            if(!selected.length)throw Error(paired?'请为要变更的商品选择新规格':'请选择要办理的商品')
            request[name]=selected.map(([number])=>number)
            if(paired)request[paired]=selected.map(([,pick])=>pick.value)
          })
        }else throw Error('此表单包含暂不支持的字段')
      }
    }catch(e){message.textContent=e.message;return}
    form.append(message)
    const submit=el(form,'button','生成确认单','primary')
    submit.onclick=async()=>{
      if(token!==this.token||!host.contains(form))return
      submit.disabled=true
      try{
        const request={action:spec.action}
        if(order)request.order_id=order.单号
        for(const read of readers)read(request)
        const q=await this.api('proposals',request)
        if(token!==this.token)return
        $('#account').open=false
        this.present(q)
      }catch(e){message.textContent=e.message}
      finally{submit.disabled=false}
    }
  },
  present(q){
    const root=$('#proposal'),token=this.token
    root.replaceChildren()
    el(root,'strong','请核对模拟变更 · 5 分钟内有效')
    el(root,'p',q.preview)
    const error=el(root,'p','','risk')
    for(const [accepted,label] of [[true,'确认执行'],[false,'放弃']]){
      el(root,'button',label,accepted?'primary':'').onclick=async()=>{
        if(token!==this.token||!root.contains(error))return
        const buttons=root.querySelectorAll('button')
        buttons.forEach(b=>b.disabled=true)
        try{
          const r=await this.api('proposals/'+q.id+'/confirm',{accepted})
          if(token!==this.token||!root.contains(error))return
          root.replaceChildren()
          say((accepted?'系统回执 · ':'')+r.message);await this.refresh()
        }catch(e){error.textContent=e.message;buttons.forEach(b=>b.disabled=false)}
      }
    }
  },
  async directory(){
    const root=$('#customerList')
    root.replaceChildren()
    try{
      const customers=await admin('retail/customers?offset='+this.offset,null)
      for(const c of customers){
        const btn=el(root,'button',c.email+' · '+(c.statuses||'无订单'))
        btn.onclick=()=>{
          if(busy)return
          reset();tab(false);this.login({email:c.email})
        }
      }
      if(this.offset)el(root,'button','上一页').onclick=()=>{this.offset-=20;this.directory()}
      if(customers.length===20)el(root,'button','下一页').onclick=()=>{this.offset+=20;this.directory()}
    }catch(e){root.textContent=e.message}
  }
}
